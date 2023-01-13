#include "colour_factors.h"
#include "device_colour_factors_data.cuh"

void Device_colour_factors_data_deleter::operator()(
    Device_colour_factors_data* d)
{
  delete d;
}
