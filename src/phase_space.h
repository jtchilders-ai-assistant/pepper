#pragma once

#include "config.h"
#include "settings.h"
#include "print.h"
#include "src/timing.h"
#include "vec4.h"
#include <memory>
#include <vector>

class Event_data;
class Process;

class Phase_Space_Generator {

public:
  virtual ~Phase_Space_Generator() = default;

  virtual void fill_momenta (Event_data &) const;
  virtual void update_weights (Event_data &) const;
  virtual void update_weights_and_train (Event_data &);
  virtual double flux_factor() const;
  virtual void set_fixed_momenta(std::vector<Vec4> mom);
  virtual void optimize();

  double e_cms;
  double should_optimize {false};
};

std::unique_ptr<Phase_Space_Generator> create_phase_space_generator(const Settings&,
								    const Process&);
