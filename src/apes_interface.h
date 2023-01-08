#pragma once

#include "phase_space.h"

#if APES_FOUND
#include "Channel/ChannelNode.hh"
#include "Channel/Integrand.hh"
#include "Channel/MultiChannel.hh"
#include "Model/Model.hh"
#include "Channel/Channel.hh"
#include "Tools/Cuts.hh"

#include "process.h"

namespace detail{
  struct apes_cuts{
    double dR;
    double smin;
    double ptmin;
    double etamax;
  };

  struct apes_settings{
    int num_s_channels{99};
    int num_vegas_bins{20};
  };
};

class Apes : public virtual Phase_Space_Generator {
  Apes(Process&, Settings&);

  // methods used in the point generation phase
  double flux_factor() const override { return 1; };
  void fill_momenta (Event_data &) const override;
  void update_weights (Event_data &) const override;

  // helper functions to create necessary apes objects
  void set_model_masses(apes::Model&);
  apes::Cuts init_cuts(detail::apes_cuts &, std::vector<int> &, apes::Model);

  // methods to train the integrator, i.e. optimize vegas grids and
  // channel weights
  void optimize() override;
  void add_train_data();
};
#else
// TODO handle this case more gracefully
// currently this will give errors somewhere unexpected
#endif
