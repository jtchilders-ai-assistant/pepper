#include "permutations.h"
#include "device_permutations.cuh"

const Permutations_t* Permutations::h_or_d() const
{ return d->d; }

void Permutations::initialise_device_data()
{
  // We can not use std::make_unique, because we use a custom deleter.
  d.reset(new Device_permutations {*this});
}
