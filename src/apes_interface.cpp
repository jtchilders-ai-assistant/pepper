#include "apes_interface.h"

#if APES_FOUND
void Apes::fill_momenta(Event_data& evt) const{
  return;
}

void Apes::update_weights(Event_data& evt) const{
  return;
}

void Apes::adapt(){
  return;
}

void Apes::add_train_data(){
  return;
}

void Apes::freeze(){
  return;
}


#else
#endif
