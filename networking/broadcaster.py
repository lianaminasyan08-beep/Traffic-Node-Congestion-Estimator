"""Application events are queued; actual published/received counters come from libp2p."""
class Broadcaster:
    def __init__(self,network,node,ledger):
        self.network,self.node,self.ledger=network,node,ledger;self.broadcast_count=0;self.last_event=None
    def broadcast(self,event):
        connected=self.network.broadcast(event);self.broadcast_count+=1
        self.last_event={'type':event.get('type'),'state':event.get('state'),'connected_at_submission':connected}
        self.ledger.append('P2P_EVENT_SUBMITTED',self.last_event)
        return connected
