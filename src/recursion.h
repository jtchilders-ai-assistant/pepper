#ifndef RECURSION_H
#define RECURSION_H

class Event_data;
class Melia_permutations;
class Helicity_configurations;

void prepare_recursion(Event_data&, const Helicity_configurations&,
                       const Melia_permutations&, int perm_index);

#endif
