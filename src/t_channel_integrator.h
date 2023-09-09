#ifndef T_CHANNEL_INTEGRATOR
#define T_CHANNEL_INTEGRATOR


#include "config.h"
#include "event_data.h"
#include "phase_space.h"
#include "flavour_process.h"
#include "Vegas.h"
// Chili includes
#include "compiler_warning_macros.h"

namespace detail {
struct Cuts_data;
}

class T_Channel : public Phase_space_generator {
public:
  T_Channel(const Flavour_process&, const Settings&);
  ~T_Channel() override;

  void init_cuts(const detail::Cuts_data&);
  void fill_momenta(Event_data&) const override;
  void update_weights(Event_data&) const override;
  int n_random_numbers() const override
  {
    return 3*(n_ptcl-2)-4+2;
  }

  bool is_host_only() const override { return false; }
  void stop_optimisation();
  void optimise();
  void add_training_data(Event_data& evt);

  void write_to_cache(const std::string& procname)
  {
    fs::path out_path {Paths::cache + "/t_channel/"};
    fs::create_directories({out_path});
    vegas.WriteOut(out_path.string() + procname + ".vegas");
  }

  void read_from_cache(const std::string& procname)
  {
    fs::path out_path {Paths::cache + "/t_channel/"};
    fs::create_directories({out_path});
    vegas.ReadIn(out_path.string() + procname + ".vegas");
  }

private:
  int n_ptcl;
  int type;
  mutable Vegas vegas;
  mutable double vegas_map_duration {0};
  mutable double vegas_weight_duration {0};

#if CUDA_FOUND
  detail::Cuts_data* data;
  double *d_etmin;
  double *d_ms;
#else
  std::unique_ptr<detail::Cuts_data> data;
#endif
  std::vector<double> etmin;
  std::vector<double> ms;

};

#endif
