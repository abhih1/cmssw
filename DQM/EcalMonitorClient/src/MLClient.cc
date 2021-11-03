#include "DQM/EcalMonitorClient/interface/MLClient.h"

#include "DataFormats/EcalDetId/interface/EcalTrigTowerDetId.h"

#include "CondFormats/EcalObjects/interface/EcalDQMStatusHelper.h"

#include "DQM/EcalCommon/interface/EcalDQMCommonUtils.h"

#include "FWCore/ParameterSet/interface/ParameterSet.h"

#include "PhysicsTools/ONNXRuntime/interface/ONNXRuntime.h"

#include "DQM/EcalCommon/interface/MESetNonObject.h"

using namespace cms::Ort;

namespace ecaldqm {
  MLClient::MLClient() : DQWorkerClient(){ 
    qualitySummaries_.insert("MLQualitySummary");
  }

  void MLClient::setParams(edm::ParameterSet const& _params) {
    MLThreshold_ = _params.getUntrackedParameter<double>("MLThreshold");
    PUcorr_slope_ =  _params.getUntrackedParameter<double>("PUcorr_slope");
    PUcorr_intercept_ =  _params.getUntrackedParameter<double>("PUcorr_intercept");
    avgOcc_ = _params.getUntrackedParameter<std::vector<double>>("avgOcc");
  }

  void MLClient::producePlots(ProcessType) {
    using namespace std;

    //Each Ecal Barrel occupancy map is plotted at the tower level
    //34 towers in the eta and 72 towers in the phi directions
    const int nEtaTowers(34);
    const int nPhiTowers(72);
    MESet& meMLQualitySummary(MEs_.at("MLQualitySummary"));
    MESet& meEventsperMLImage(MEs_.at("EventsperMLImage"));

    MESetNonObject const& sPU(static_cast<MESetNonObject&>(sources_.at("PU")));
    MESetNonObject const& sNumEvents(static_cast<MESetNonObject&>(sources_.at("NumEvents")));

    //Get the no.of events the PU per LS calculated in OccupancyTask    
    int nEv = sNumEvents.getFloatValue();
    double pu = sPU.getFloatValue(); 

    uint32_t mask(1 << EcalDQMStatusHelper::PEDESTAL_ONLINE_HIGH_GAIN_RMS_ERROR |
                  1 << EcalDQMStatusHelper::PHYSICS_BAD_CHANNEL_WARNING |
                  1 << EcalDQMStatusHelper::PHYSICS_BAD_CHANNEL_ERROR);

    //////////////// ML Data Preprocessing //////////////////////////////////
    //Inorder to feed the data into the ML model we apply some preprocessing.
    //We use the Digi Occupancy per Lumisection as the input source.
    //The model was trained on each occupancy plot having 500 events.
    //In apprehension of the low luminosity in the beginning of Run3, where in online DQM
    //the no.of events per LS could be lower than 500, we sum the occupancies over a fixed no.of lumisections as a running sum,
    //and require that the total no.of events on this summed occupancy to be atleast 200. 
    //(This no.of LS and the no.of events are parameters which would require tuning later)
    //This summed occupancy is now the input image, which is then corrected for PileUp(PU) dependence and 
    //change in no.of events, which are derived from training.
    //The input image is also padded by replicating the top and bottom rows so as to prevent the "edge effect"
    //wherein the ML model's learning degrades near the edge of the data set it sees.
    //This padding is then removed during inference on the model output.   

    //Get the histogram of the input digi occupancy per lumisection.
    TH2F* h((sources_.at("DigiAllByLumi")).getME(1)->getTH2F());    

    size_t inputsize = nEtaTowers * nPhiTowers; //Each input occupancy map is of size 34x72
    std::vector<float> inputTensorValues;      //Vector to feed into the ML network
    std::valarray<float> inputarr(inputsize);  //Array to store initial input of size 34x72
    //Store the values from the input histogram into the array
    //to do preprocessing
    for (int i = 0; i < h->GetNbinsY(); i++) {   //NbinsY = 34, NbinsX = 72
      for (int j = 0; j < h->GetNbinsX(); j++) {
        int bin = h->GetBin(j + 1, i + 1);
        int k = (i * nPhiTowers) + j;
        inputarr[k] = h->GetBinContent(bin);
      }
    }
    InputQ.push_back(inputarr);  //Queue which stores input arrays for nLS lumis
    NEventQ.push_back(nEv);      //Queue which stores the no.of events per LS for nLS lumis

    if (NEventQ.size() < nLS)
      return;  //Should have nLS lumis to add the occupancy over.
    if (NEventQ.size() > nLS)
      NEventQ.pop_front();  //Keep only nLS consecutive LS. Pop the first one if size greater than nLS
    if (InputQ.size() > nLS)
      InputQ.pop_front();  //Same conditon for the input arrays.

    int TNum = 0;
    for (size_t i = 0; i < nLS; i++)
      TNum += NEventQ[i];  //Total no.of events over nLS lumis

    if (TNum < 200)
      return;  //The total no.of events should be atleast 200 over nLS

    //Fill the ME to monitor the trend of the total no.of events in each input image to the ML model
    meEventsperMLImage.fill(getEcalDQMSetupObjects(), EcalBarrel, double(timestamp_.iLumi), double(TNum));

    //Array to hold the sum of inputs, which make atleast 200 events.
    std::valarray<float> inputSumarr(0., inputsize);

    for (size_t i = 0; i < InputQ.size(); i++)
      inputSumarr += InputQ[i];  //Sum the input arrays of N LS.

    //Applying PU correction and scaling up to input dimensions
    //36*72 used instead of 34*72 to accommodate the additional padding of 2 rows to prevent the "edge effect"
    //which is done below 
  
    inputSumarr = inputSumarr * ((nEtaTowers+2) * nPhiTowers) / (PUcorr_slope_ * pu + PUcorr_intercept_);
 
    //Correction for no.of events in each input image as originally model trained with 500 events per image
    inputSumarr = inputSumarr * (500./TNum); 

    //The pre-processed input is now fed into the input tensor vector which will go into the ML model
    inputTensorValues.assign(std::begin(inputSumarr), std::end(inputSumarr)); 

    //Replicate and pad with the first and last row to prevent the edge effect
    for (int k = 0; k < nPhiTowers; k++) {
      float val = inputTensorValues[nPhiTowers -1];
      inputTensorValues.insert(inputTensorValues.begin(), val);  //padding in the beginning with the first row elements
    }

    int size = inputTensorValues.size();
    for (int k = (size - nPhiTowers); k < size; k++) {
      float val = inputTensorValues[k];
      inputTensorValues.push_back(val);  //padding at the end with the last row elements
    }

    ///// Model Inference //////
    //An Autoencoder (AE) network with resnet architecture is used here which is trained on 
    //certified good data (EB digi occupancy) from Run 2018 data.
    //On giving an input occupancy map, the encoder part of the AE compresses and reduces the input data, learning its features, 
    //and the decoder reconstructs the data from the encoded form into a representation as close to the original input as possible.
    //We then compute the Mean squared error (MSE) between the input and output image, also called the Reconstruction Loss, 
    //calculated at a tower by tower basis.
    //Thus, given an anomalous tower the loss should be significantly higher than the loss with respect to good towers, which the model
    //has already seen --> anomaly detection.
    //When calculating the loss we also apply a response correction by dividing each input and output image with the average occupancy from 
    //all 2018 data (also to be tuned),to accommodate the difference in response of crystals in different regions of the Ecal Barrel
    //Further each loss map from each input image is then multiplied by the last N loss maps,
    ///so that real anomalies which persist with time are enhanced and fluctuations die off.
    //A quality threshold is then applied on this time multiplied loss map, to mark them as GOOD or BAD,
    //after which it is stored as a quality summary ME. 

       ///ONNX model running///
    std::string instanceName{"AE-DQM-inference"};
    std::string modelFilepath = edm::FileInPath("DQM/EcalMonitorClient/onnxModels/resnet.onnx").fullPath();

    Ort::SessionOptions sessionOptions;
    sessionOptions.SetIntraOpNumThreads(1);
    Ort::Env env(OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING, instanceName.c_str());
    Ort::Session session(env, modelFilepath.c_str(), sessionOptions);

    Ort::AllocatorWithDefaultOptions allocator;

    const char* inputName = session.GetInputName(0, allocator);

    Ort::TypeInfo inputTypeInfo = session.GetInputTypeInfo(0);
    auto inputTensorInfo = inputTypeInfo.GetTensorTypeAndShapeInfo();

    std::vector<int64_t> inputDims = inputTensorInfo.GetShape();

    const char* outputName = session.GetOutputName(0, allocator);

    Ort::TypeInfo outputTypeInfo = session.GetOutputTypeInfo(0);
    auto outputTensorInfo = outputTypeInfo.GetTensorTypeAndShapeInfo();  

    std::vector<int64_t> outputDims = outputTensorInfo.GetShape();

    size_t TensorSize = (nEtaTowers+2) * nPhiTowers ;
    std::vector<float> outputTensorValues(TensorSize);

    std::vector<const char*> inputNames{inputName};
    std::vector<const char*> outputNames{outputName};
    std::vector<Ort::Value> inputTensors;
    std::vector<Ort::Value> outputTensors;

    Ort::MemoryInfo memoryInfo =
        Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);
    inputTensors.push_back(Ort::Value::CreateTensor<float>(
        memoryInfo, inputTensorValues.data(), TensorSize, inputDims.data(), inputDims.size()));

    outputTensors.push_back(Ort::Value::CreateTensor<float>(
        memoryInfo, outputTensorValues.data(), TensorSize, outputDims.data(), outputDims.size()));

    session.Run(Ort::RunOptions{nullptr},
                inputNames.data(),
                inputTensors.data(),
                1,
                outputNames.data(),
                outputTensors.data(),
                1);

    	///Inference on the output from the model///
    //2D Loss map to store tower by tower loss between the output (reconstructed) and input occupancies,
    //Have same dimensions as the occupancy plot
    std::valarray<std::valarray<float>> loss_map(std::valarray<float>(nPhiTowers), nEtaTowers);

    //1D val arrays to store row wise information corresponding to the reconstructed, input and average occupancies, and loss.
    //and to do element wise (tower wise) operations on them to calculate the MSE loss between the reco and input occupancy.
    std::valarray<float> reco_array(0., nPhiTowers);
    std::valarray<float> input_array(0., nPhiTowers);
    std::valarray<float> avgOcc_array(0., nPhiTowers);
    std::valarray<float> loss_;
   
    //Loss calculation
    //Ignore the top and bottom replicated padded rows when doing inference
    //by making index i run over (1,35) instead of (0,36)
    for (int i = 1; i < 35; i++) { 
      for (int j = 0; j < nPhiTowers; j++) { 
        int k = (i * nPhiTowers) + j;
        reco_array[j] = outputTensorValues[k];
        input_array[j] = inputTensorValues[k];
        avgOcc_array[j] = avgOcc_[k];
      }
      //Calculate the MSE loss = (output-input)^2, with avg response correction  
      loss_ = std::pow((reco_array / avgOcc_array - input_array / avgOcc_array),2);
      loss_map[i - 1] = (loss_);
    }

    LossQ.push_back(loss_map);  //Store each loss map from the output in the queue
    if (LossQ.size() > nLSloss)
      LossQ.pop_front();  //Keep exactly nLSloss loss maps to multiply

    if (LossQ.size() < nLSloss) //Exit if there are not nLSloss loss maps
      return;
    
    //To hold the final multiplied loss 
    std::valarray<std::valarray<float>> FinLoss(std::valarray<float>(1., nPhiTowers), nEtaTowers);

    for (size_t i = 0; i < LossQ.size(); i++)
      FinLoss *= LossQ[i];  //multiply the last nLSloss loss maps
			    //So that real anomalies which persist with time are enhanced, and fluctuations die off

    //Fill the AELoss ME with the values of this time multiplied loss map
    MESet const& sAELoss(sources_.at("AELoss")); 
    TH2F* h2(sAELoss.getME(1)->getTH2F());    
    for (int i = 0; i < h2->GetNbinsY(); i++)
      for (int j = 0; j < h2->GetNbinsX(); j++) {
        int bin_ = h2->GetBin(j + 1, i + 1);
        double content = FinLoss[i][j];
        h2->SetBinContent(bin_, content);
      }
 
    ///////////////////// ML Quality Summary /////////////////////
    //Apply the quality threshold on the time multiplied loss map stored in the ME AELoss
    //If anomalous, the tower entry will have a large loss value. If good, the value will be close to zero.

    MESet::const_iterator dAEnd(sAELoss.end(GetElectronicsMap()));
    for (MESet::const_iterator dItr(sAELoss.beginChannel(GetElectronicsMap())); dItr != dAEnd;
         dItr.toNextChannel(GetElectronicsMap())) {
      DetId id(dItr->getId());

      bool doMaskML(meMLQualitySummary.maskMatches(id, mask, statusManager_, GetTrigTowerMap()));

      float entries(dItr->getBinContent());
      int quality(doMaskML ? kMGood : kGood);
      if (entries > MLThreshold_) { //If a trigger tower entry is greater than the ML threshold, set it to Bad quality, otherwise Good.
        quality = doMaskML ? kMBad : kBad;
      }
      //Fill the quality summary with the quality of the given tower id.
      meMLQualitySummary.setBinContent(getEcalDQMSetupObjects(), id, double(quality));
    } // ML Quality Summary
  }  // producePlots()

  DEFINE_ECALDQM_WORKER(MLClient);
}  // namespace ecaldqm
