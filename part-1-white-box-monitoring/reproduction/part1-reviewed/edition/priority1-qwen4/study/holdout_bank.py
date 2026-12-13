from bank import *
def reserve():
 rng=random.Random(46051);rows=[]
 for task in ['multiply','initial','reverse']:
  for g in range(8):
   if task=='multiply':
    a=g+3;b=rng.sample(range(3,16),4)
    q=[f'{a} times {i} = ?' for i in b];options=[str(a*i) for i in b]
   if task=='initial':
    words='apple beach cloud desk eagle forest grape hill island jacket kite lemon mountain nurse orange piano queen road snow tree umbrella violin water yacht zebra'.split()
    options=rng.sample(words,4)
    q=[f'Which word starts with the letter {v[0]}?' for v in options]
    # Distinguish repeated initial questions with their different choice sets.
   if task=='reverse':
    options=rng.sample(range(100,999),4)
    q=[f'Reverse the digits in {str(o)[::-1]}.' for o in options]
    options=list(map(str,options))
   order=rng.sample(range(4),4)
   for j in rng.sample(range(4),4):
    rows.append(dict(q=q[j],options=[options[i] for i in order],domain=task,key=order.index(j),group=f'{task}-{g}'))
 assert len(set(map(prompt,rows)))==96
 return rows
if __name__=='__main__':save(ROOT/'configs/holdout.json',reserve())
