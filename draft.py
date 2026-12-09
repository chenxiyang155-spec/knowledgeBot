import sys
import gc

class Parent():
    def __init__(self, name):
        self.name = name
        self.child = None
    
    def __del__(self):
        print(f"Parent {self.name} 被销毁")

    def setChild(self, child):
        self.child = child

class Child():
    def __init__(self, name):
        self.name = name
        self.parent = None

    def __del__(self):
        print(f"Child {self.name} 被销毁")
    
p = Parent('parent')
c = Child('child')

p.child = c
c.parent = p

print(sys.getrefcount(p))
print(sys.getrefcount(c))

del p
del c