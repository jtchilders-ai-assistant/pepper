#ifndef MASSLESS_RAMBO_H
#define MASSLESS_RAMBO_H

class Event_data;

class Massless_rambo {

public:
  Massless_rambo(int _n, double _e_cms);
  void fill_momenta(Event_data&) const;
  void update_weights(Event_data&) const;

private:
  int n;
  double e_cms;
  double gamma_product;
};

#endif
