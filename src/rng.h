#ifndef RNG_H
#define RNG_H

class Event_data;

void init_random_seed();
void fill_random_numbers(Event_data&);
int r_to_int_range(double r, int min, int max);

#endif
