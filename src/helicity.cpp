#include "helicity.h"

std::ostream& operator<<(std::ostream& os, Helicity h)
{
  switch (h) {
    case Helicity::unset:
      return os << "unset";
    case Helicity::plus:
      return os << "+";
    case Helicity::minus:
      return os << "-";
  }
  return os;
}

