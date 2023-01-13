#include "phase_space.h"
#include "rambo.h"
#include <stdexcept>

#if APES_FOUND
#include "apes_interface.h"
#endif

// factory to create PS generators
std::unique_ptr<Phase_Space_Generator>
create_phase_space_generator(const Process& proc, const Settings& s) {
  if(s.ps_generator == "Rambo"){
    return std::make_unique<Rambo>(proc,s.e_cms);
  } else if(s.ps_generator == "Apes"){
#if APES_FOUND && CUDA_FOUND
    throw std::invalid_argument {
      "Can not use Apes as phase space generator when CUDA is enabled, because"
      " Apes itself does not yet support CUDA."};
#elif !APES_FOUND
    throw std::invalid_argument {
      "Can not use Apes as phase space generator because it has not been found"
      " at configuration."};
#else
    return std::make_unique<Apes>(proc,s);
#endif
  } else {
    throw std::invalid_argument {
      "Phase Space Generator " + s.ps_generator + " could not be found"};
  }
}



// default methods in case these are not implemented by derived classes
void Phase_Space_Generator::fill_momenta (Event_data & evt) const {
  (void) evt;
  ERROR("Setting fill momenta has not been implemented for this PS Generater");
}

void Phase_Space_Generator::update_weights (Event_data & evt) const {
  (void) evt;
  ERROR("Setting fill momenta has not been implemented for this PS Generater");
}

void Phase_Space_Generator::update_weights_and_train (Event_data & evt) {
    update_weights(evt);
}

void Phase_Space_Generator::set_fixed_momenta(std::vector<Vec4> mom){
  (void) mom;
  ERROR("Setting fixed momenta has not been implemented for this PS Generater");
}

double Phase_Space_Generator::flux_factor() const {
  // TODO this should be PS-gen independant
  return 0;
}

void Phase_Space_Generator::optimize() {
  return;
}

