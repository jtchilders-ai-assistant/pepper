#ifndef BG2_APES_INTERFACE_H
#define BG2_APES_INTERFACE_H

#include "phase_space.h"

#if APES_FOUND && !CUDA_FOUND
// Apes includes
#include "compiler_warning_macros.h"
BG2_SUPPRESS_COMMON_WARNINGS_PUSH
#include "Channel/ChannelNode.hh"
#include "Channel/Integrand.hh"
#include "Channel/MultiChannel.hh"
#include "Model/Model.hh"
#include "Channel/Channel.hh"
#include "Tools/Cuts.hh"
BG2_SUPPRESS_COMMON_WARNINGS_POP

// BlockGen2
#include "event_data.h"
#include "process.h"

namespace detail {
  struct apes_cuts {
    double dR;
    double smin;
    double ptmin;
    double etamax;
  };

  struct apes_settings {
    int num_s_channels {99};
    int num_vegas_bins {20};
  };
};

class Apes : public virtual Phase_Space_Generator {
public:
  Apes(const Process&, const Settings&);

  // methods used in the point generation phase
  double flux_factor() const override { return _flux_factor; };
  void fill_momenta (Event_data &) const override;
  void update_weights (Event_data &) const override;

  // helper functions to create necessary apes objects
  void set_model_masses(apes::Model&);
  apes::Cuts init_cuts(detail::apes_cuts &, std::vector<int> &, apes::Model);

  // methods to train the integrator, i.e. optimize vegas grids and
  // channel weights
  void optimize() override;
  void add_train_data();

  // methods to handle apes Multichannel
  size_t NChannels() const { return integrator.NChannels(); }
  size_t Dimensions() const { return integrator.Dimensions(); }

private:
  // mutable int n_errors {0};
  double _flux_factor;
  apes::MultiChannel integrator;
  // TODO: can we use the BG2 Four-Vector class?
  apes::Integrand<apes::FourVector> integrand;
};
#else
// TODO handle this case more gracefully
// Currently we cannot use Apes in combination with the cuda version and
// we cannot use apes when not installed
#endif

#endif
