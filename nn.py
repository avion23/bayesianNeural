# ... existing code ...

def train_model(learning_rate, activation_index, epochs):
    # Adjusted code block here...
    model = SimpleNN(input_dim, activation_index)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):  # Added parameter 'epochs' here
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = F.mse_loss(output, batch_y)
            loss.backward()
            optimizer.step()
    return model

# ... existing code ...
