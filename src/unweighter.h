#ifndef UNWEIGHTER_H
#define UNWEIGHTER_H

class Event_data;

struct Unweighter {

  Unweighter(double _w_max) : w_max {_w_max} {};
  void unweight(Event_data&) const;
  bool enabled() const { return w_max > 0.0; }

  // For a negative or zero w_max, unweight() does nothing.
  double w_max {-1.0};
  double weight_factor {1.0};
};

#endif
