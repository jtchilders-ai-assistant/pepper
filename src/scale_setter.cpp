#include "scale_setter.h"
#include "event_data.h"
#include "math.h"
#include "scale_setter_kernels.h"
#include "sm.h"


/// Scale setter factory function {{{

std::unique_ptr<Scale_setter> create_scale_setter(const std::string& spec)
{
  if (spec == "m_Z^2") {
    return std::make_unique<Fixed_scale_setter>(square(sm_properties::getInstance().hmass(Z)));
  }
  if (spec == "H_Tp^2") {
    return std::make_unique<Htp2_scale_setter>();
  }
  throw std::invalid_argument {"Unknown scale setter: " + spec};
}


/// Fixed scale setter implementation {{{

Fixed_scale_setter::Fixed_scale_setter(double _mu2) : mu2 {_mu2} {}

void Fixed_scale_setter::fill_scales(Event_handle& evt) const
{
  const auto& _mu2 = mu2;
  RUN_TEST2_KERNEL(fixed_scale_setter_kernel, evt, _mu2);
}


/// H_Tp^2 scale setter implementation {{{

void Htp2_scale_setter::fill_scales(Event_handle& evt) const
{
  RUN_TEST2_KERNEL(htp2_scale_setter_kernel, evt);
}
