""" Function for evaluation of trained model on a dataset. This was adapted from the lectures """

def evaluate_model(model_builder, data_set, class_names, title =''):
  # retrieve features (i.e. images) and labels
  x = torch.stack([t[0] for t in data_set])
  y = torch.as_tensor([t[1] for t in data_set])

  # apply the model to all images (no gradient needed) and convert back to torch tensor
  with torch.no_grad():
    predicitions = torch.from_numpy(model_builder.predict(x))

  # convert predictions to probabilities and get predicted class labels
  probab = nn.Softmax(dim=1)(predicitions)
  y_pred = torch.argmax(probab, dim=1)

  # evaluate accuracy
  correct = (y_pred == y).float()
  accuracy = correct.mean().item()

  # confusion matrices: raw counts, and normalised so that each row adds up to 1
  labels = list(range(len(class_names)))
  cm = confusion_matrix(y, y_pred, labels=labels)
  cm_norm = confusion_matrix(y, y_pred, labels=labels, normalize='true')

  # plot confusion matrices
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
  ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax1, colorbar=False)
  ax1.set_title('%s Confusion Matrix (counts)' %title)

  ConfusionMatrixDisplay(cm_norm, display_labels=class_names).plot(
        ax=ax2, colorbar=False, values_format ='.2f')
  ax2.set_title('%s Confusion Matrix (normalised)' %title)
  ax1.tick_params(axis='x', rotation=20)
  ax2.tick_params(axis='x', rotation=20)
  fig.tight_layout()
  plt.show()

  # recall of each class = diagonal of the normalised confusion matrix
  for name, recall in zip(class_names, cm_norm.diagonal()):
    print(' recall %-20s %.3f' %(name, recall))

  print("%s Overall Accuracy: %.4f" %(title, accuracy))
  return accuracy
