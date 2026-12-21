"""Training-only permutation of the sampled zero slots across same-tick transitions."""
def prioritize(draws, previous_vx, fraction):
    speed = previous_vx.abs()
    credit = .35 * (speed >= .5).float() + .15 * (speed >= .7).float()
    order = (draws - credit).argsort()
    # Same count as independent Bernoulli draws. Initial commands are never reordered.
    return order.argsort() < (draws < fraction).sum()


