#include "helicity_configurations.h"
#include "print.h"
#include <string>

std::string to_string(Helicity_mode h)
{
  switch (h) {
  case Helicity_mode::sampling:
    return "Sampling";
  case Helicity_mode::summing:
    return "Summing";
  case Helicity_mode::cached_summing:
    return "Cached summing";
  }
}

Helicity_mode to_helicity_mode(const std::string& s)
{
  if (s.find("amp") != std::string::npos)
    return Helicity_mode::sampling;
  if (s.find("ach") != std::string::npos)
    return Helicity_mode::cached_summing;
  if (s.find("um") != std::string::npos)
    return Helicity_mode::summing;
  throw std::invalid_argument {"`" + s +
                               "' can not be translated to a helicity mode."};
}

bool Helicity_configurations::advance()
{
  current++;
  VAR(current);
  switch (mode) {
  case Helicity_mode::summing:
  case Helicity_mode::cached_summing:
    return (current < n_helicities);
  case Helicity_mode::sampling:
    return (current < 1);
  }
}
