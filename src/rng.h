#ifndef RNG_H
#define RNG_H

class Event_data;

void init_random_seed();
double r();
int ri(int min, int max);
void fill_random_numbers(Event_data&);

#endif
