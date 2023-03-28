#include "scale_setter.h"
#include "fixed_scale_setter.h"
#include "ht_scale_setter.h"
#include "math.h"
#include "sm.h"

std::unique_ptr<Scale_setter> create_scale_setter(const std::string& spec)
{
  if (spec == "m_Z^2") {
    return std::make_unique<Fixed_scale_setter>(square(mass(Z)));
  }
  if (spec == "H_Tp^2") {
    return std::make_unique<Ht_scale_setter>();
  }
  throw std::invalid_argument {"Unknown scale setter: " + spec};
}
