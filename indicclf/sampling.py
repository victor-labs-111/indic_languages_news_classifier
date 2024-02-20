def sample_budget(train, budget, seed):
    """random subset of the training data"""
    if budget >= len(train):
        return train
    return train.sample(n=budget, random_state=seed)
