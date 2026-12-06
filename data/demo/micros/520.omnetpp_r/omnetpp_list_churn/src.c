/* Mimics 520.omnetpp_r message/object linked structures churned by the
   simulator (cmessageheap.cc neighbour links, src/simulator). Random
   insert/remove on a 1M-node doubly linked list: pointer + branch bound. */
#include <stdint.h>
#include <stdlib.h>
#define N (1u*1024*1024)
typedef struct Node { struct Node *next, *prev; uint64_t key; } Node;
static Node pool[N];
static volatile uint64_t sink;
static uint64_t rs = 4242424242424242ull;
static uint64_t xr(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
int main(void){
    Node head = {&head, &head, 0};
    for (uint64_t i=0;i<N;i++){ pool[i].key = xr(); }
    uint64_t live=0, s=0;
    for (uint64_t op=0; op<600000000ull; op++){
        uint64_t idx = xr() % N;
        Node *n = &pool[idx];
        if (n->prev == NULL && n->next == NULL && n != &head){
            Node *at = head.next; uint64_t steps = xr() % 8;
            while (steps-- && at->next != &head) at = at->next;
            n->next = at->next; n->prev = at; at->next->prev = n; at->next = n; live++;
        } else if (n->prev != NULL){
            n->prev->next = n->next; n->next->prev = n->prev; n->prev=NULL; n->next=NULL; live--;
        }
        s += live;
    }
    sink = s;
    return 0;
}
