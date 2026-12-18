"""Full-batch multinomial logistic regression without an intercept."""

import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def iris_split():
    features, labels = load_iris(return_X_y=True)
    train, test, y_train, y_test = train_test_split(
        features, labels, test_size=0.3, random_state=17, stratify=labels
    )
    scaler = StandardScaler().fit(train)
    return [(torch.tensor(scaler.transform(x)), torch.tensor(y, dtype=torch.long))
            for x, y in [(train, y_train), (test, y_test)]]


def train_model(train, test, steps=10, rate=0.5):
    features, labels = train
    test_features, test_labels = test
    classes = len(torch.unique(labels))
    weight = features.new_zeros((classes, features.shape[1]), requires_grad=True)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD([weight], lr=rate)
    history = []
    for iteration in range(steps + 1):
        scores = features @ weight.T
        loss = loss_fn(scores, labels)
        if iteration % 2 == 0 or iteration == steps:
            with torch.no_grad():
                test_scores = test_features @ weight.T
                history.append((iteration, loss.item(), loss_fn(test_scores, test_labels).item(),
                                (scores.argmax(1) == labels).double().mean().item(),
                                (test_scores.argmax(1) == test_labels).double().mean().item()))
        if iteration < steps:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return weight.detach(), history


if __name__ == "__main__":
    _, history = train_model(*iris_split())
    print("Step   Train loss   Test loss   Train accuracy   Test accuracy")
    for i, train_loss, test_loss, train_acc, test_acc in history:
        print(f"{i:4}   {train_loss:10.4f}   {test_loss:9.4f}   {train_acc:14.1%}   {test_acc:13.1%}")
