from train import *
from score import build_input,status
for s in sys.argv[1:]:
 run(s)
 build_input(s,*prepare(s))
 status(s)
