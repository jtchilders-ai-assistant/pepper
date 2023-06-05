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

  // Users can call this to decide if the integration should be stopped.
  // Non-saturation means that not all of the processes have been sampled.
  bool has_saturated() const;

private:
  std::vector<Weight_histogram> weight_histograms;
  Process& proc;

  bool diagnostic_output_enabled;
};
