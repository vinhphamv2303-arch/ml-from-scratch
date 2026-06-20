def train(model, X, y, optimizer, epochs=1000, verbose=True):
    history = []

    for epoch in range(epochs):
        grads, loss = model.compute_gradients(X, y)
        optimizer.step(model.params, grads)

        history.append(loss)

        if verbose and epoch % 100 == 0:
            print(f"Epoch {epoch}: loss = {loss:.6f}")

    return history