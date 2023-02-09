#ifndef PEPPER_PHASE_SPACE_H
#define PEPPER_PHASE_SPACE_H

#include "vec4.h"
#include <memory>
#include <vector>

class Event_data;
class Flavour_process;
struct Settings;

class Phase_space_generator {

public:
  Phase_space_generator(double _e_cms)
      : e_cms {_e_cms},
        _flux_factor {1.0 / (2 * e_cms * e_cms)}
  {
  }
  virtual ~Phase_space_generator() = default;

  double flux_factor() const { return _flux_factor; }

  // TODO: Should this be pure virtual functions, because they must be
  // implemented? Then we could also get rid of the run-time warnings
  // implemented in phase_space.cpp, when those are not implemented by a
  // subclass.
  // TODO: We use both optimise and train to indicate the same thing, do we not?
  // Let's unify that nomenclature.
  virtual void fill_momenta(Event_data&) const;
  virtual void update_weights(Event_data&) const;
  virtual void update_weights_and_train(Event_data&);
  virtual void set_fixed_momenta(std::vector<Vec4> mom);
  virtual void add_training_data(Event_data& evt);
  virtual void optimise();
  virtual void stop_optimisation();

protected:
  double e_cms;
  double should_optimise {false};

private:
  double _flux_factor;
};

std::unique_ptr<Phase_space_generator>
create_phase_space_generator(const Settings&, const Flavour_process&);

#endif
