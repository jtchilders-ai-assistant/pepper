#include "phase_space.h"
#include "config.h"
#include "print.h"
#include "rambo.h"
#include "settings.h"
#include "utilities.h"
#include <stdexcept>

#if APES_FOUND
#include "apes_interface.h"
#endif

// factory to create PS generators
std::unique_ptr<Phase_space_generator>
create_phase_space_generator(const Settings& s, const Flavour_process& proc)
{
  if (case_insensitive_equal(s.phase_space_settings.generator, "Rambo")) {
    return std::make_unique<Rambo>(proc, s.e_cms);
  }
  else if (case_insensitive_equal(s.phase_space_settings.generator, "Apes")) {
#if APES_FOUND && CUDA_FOUND
    throw std::invalid_argument {"Can not use Apes as phase space generator "
                                 "when CUDA is enabled, because"
                                 " Apes itself does not yet support CUDA."};
#elif !APES_FOUND
    throw std::invalid_argument {"Can not use Apes as phase space generator "
                                 "because it has not been found"
                                 " at configuration."};
#else
    return std::make_unique<Apes>(proc, s);
#endif
  }
  else {
    throw std::invalid_argument {"Phase Space Generator " +
                                 s.phase_space_settings.generator +
                                 " could not be found"};
  }
}

// default methods in case these are not implemented by derived classes
void Phase_space_generator::fill_momenta(Event_data& evt) const
{
  (void)evt;
  ERROR("Setting fill momenta has not been implemented for this PS Generater");
}

void Phase_space_generator::update_weights(Event_data& evt) const
{
  (void)evt;
  ERROR("Setting fill momenta has not been implemented for this PS Generater");
}

void Phase_space_generator::update_weights_and_train(Event_data& evt)
{
  update_weights(evt);
}

void Phase_space_generator::set_fixed_momenta(std::vector<Vec4> mom)
{
  (void)mom;
  ERROR("Setting fixed momenta has not been implemented for this PS Generater");
}

double Phase_space_generator::flux_factor() const
{
  // TODO: this should be independent of the phase-space generator
  return 0;
}

void Phase_space_generator::optimise() { return; }

void Phase_space_generator::add_training_data(Event_data& evt)
{
  (void)evt;
}

void Phase_space_generator::stop_optimisation() { should_optimise = false; }
