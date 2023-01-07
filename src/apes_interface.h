#pragma once

#include "phase_space.h"

#if APES_FOUND
#include "apes.h"
class Apes : public virtual Phase_Space_Generator {
  Apes(Process&, Settings);

  // methods used in the point generation phase
  double flux_factor() const { return _flux_factor; };
  void fill_momenta (Event_data &) const override;
  void update_weights (Event_data &) const override;

  // methods used in the integration phase
  void adapt();
  void add_train_data(Event_data &);
  void freeze();
}
#else
class Apes : public virtual Phase_Space_Generator {};
#endif
