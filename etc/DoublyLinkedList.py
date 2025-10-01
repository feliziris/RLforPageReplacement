class Node():
    def __init__(self, val):
        self.val: int = val
        self.prev = None
        self.next = None
        
        
class DoublyLinkedList():
    def __init__(self, capacity):
        self.head: Node = None
        self.capacity = capacity
        self.len = 0
        
    def insert(self, node:Node):
        if self.head == None:
            self.head = node
            node.prev = self.head
            node.next = None
        else:
            node.next = self.head
            self.head.prev = node
            self.head = node
            
        self.len += 1
        
    def pop(self, idx:int) -> Node:
        target = self.head
        if idx == 0:
            self.head = target.next
            if idx != (self.len-1):
                target.next.prev = self.head
            self.len -= 1
            
            return target
        
        for i in range(idx+1):
            if i == idx:
                target.prev.next = target.next
                if idx != (self.len-1):
                    target.next.prev = target.prev
                self.len -= 1
                
                return target
            
            target = target.next
    
    def search(self, val:int) -> int|None:
        if self.head == None:
            return None
        else:
            cur = self.head
            for idx in range(self.len):
                if cur.val == val:
                    return idx
                cur = cur.next
            return None
    
    def len(self):
        return self.len