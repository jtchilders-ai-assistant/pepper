// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "phase_space.h"
#include "config.h"
#include "print.h"
#include "rambo.h"
#include "t_channel_integrator.h"
#include "settings.h"
#include "utilities.h"
#include <stdexcept>

#if Chili_FOUND
#include "chili_interface.h"
#endif

// factory to create PS generators
std::unique_ptr<Phase_space_generator>
create_phase_space_generator(const Settings& s, const Flavour_process& proc)
{
  if (case_insensitive_equal(s.phase_space_settings.generator, "Rambo")) {
    return std::make_unique<Rambo>(proc, s.e_cms);
  }
  else if (case_insensitive_equal(s.phase_space_settings.generator, "Chili")) {
#if !Chili_FOUND
    throw std::invalid_argument {"Can not use Chili as phase space generator "
                                 "because it has not been found"
                                 " at configuration."};
#elif CUDA_FOUND
    INFO("Falling back to Chili(basic) phase-space generator because"
	 " Chili is not fully avaiable on the GPU yet");
    return std::make_unique<T_channel>(proc, s);
#else
    return std::make_unique<Chili>(proc, s);
#endif
  }
  else if (case_insensitive_equal(s.phase_space_settings.generator, "Chili(basic)")) {
    return std::make_unique<T_channel>(proc, s);
  }
  else {
    throw std::invalid_argument {"Phase Space Generator " +
                                 s.phase_space_settings.generator +
                                 " could not be found"};
  }
}

void Phase_space_generator::update_weights_and_train(Event_data& evt)
{
  update_weights(evt);
}

void Phase_space_generator::optimise() {}

void Phase_space_generator::add_training_data(Event_data& evt)
{
  (void)evt;
}

void Phase_space_generator::stop_optimisation() { should_optimise = false; }

void Phase_space_generator::set_fixed_momenta(const std::vector<Vec4>&)
{
  ERROR("Fixed momenta are not supported by this phase-space generator "
        "interface. Abort.");
  abort();
}

void Phase_space_generator::write_to_cache(const std::string& procname)
{
  (void)procname;
}

void Phase_space_generator::read_from_cache(const std::string& procname)
{
  (void)procname;
}
