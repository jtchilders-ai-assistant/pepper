#include "histogram.h"
#include "math.h"
#include <vector>

class Process;

class Process_integrator {
public:
  Process_integrator(Process&, bool diagnostic_output_enabled);
  void start();
  void stop();
  void add_weight(double);

private:
  std::vector<Weight_histogram> weight_histograms;
  Process& proc;

  bool diagnostic_output_enabled;
};
