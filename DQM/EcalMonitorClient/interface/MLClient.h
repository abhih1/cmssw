#ifndef MLClient_H
#define MLClient_H

#include "DQWorkerClient.h"
#include <vector>
#include <valarray>
#include <deque>

namespace ecaldqm {

  class MLClient : public DQWorkerClient {
  public:
    MLClient();
    ~MLClient() override {}

    void producePlots(ProcessType) override;

  private:
    void setParams(edm::ParameterSet const&) override;
  
    float MLThreshold_;
    float PUcorr_slope_;
    float PUcorr_intercept_;
    size_t nLS = 3;   //No.of lumisections to add the occupancy over
    size_t nLSloss = 3;  //No.of lumisections to multiply the loss over

    std::deque<int> NEventQ; //To keep the no.of events in each occupancy plot
    std::deque<std::valarray<float>> InputQ; //To keep the input occupancy plots to be summed
    std::vector<double> avgOcc_; //To keep the average occupancy to do response correction
    std::deque<std::valarray<std::valarray<float>>> LossQ; //To keep the ML losses to be multiplied
  };

}  // namespace ecaldqm

#endif

