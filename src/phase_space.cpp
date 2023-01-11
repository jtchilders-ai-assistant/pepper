#include "phase_space.h"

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

