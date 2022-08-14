#ifndef RNG_H
#define RNG_H

class Event_data;

double r();
int ri(int min, int max);
void init_random_seed();
void fill_random_numbers(Event_data&);

#endif
