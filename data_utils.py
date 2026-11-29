""" Data handling helpers """

class TransformedTensorDataset(Dataset): #this wwas taken from lectures
  def __init__(self,x,y,transform=None):
    self.x =x
    self.y = y
    self.transform = transform


  def __getitem__(self,idx):
    x = self.x[idx]

    #apply transforms if provided
    if self.transform:
      x=self.transform(x)
    return x, self.y[idx]

  def __len__(self):
    return len(self.y)

def regroup_dataset(subset, label_map, class_names):
  """ Relabel a dataset (e.g. a subset returned by random_split) using label_map"""
  #subset  = dataset of image, original label tuples
  #label_map = dictionary of origiinal class name : new label
  #class_names = list of the original class names (index - original label)

  #note: images whoes original clas is not in the label_map are dropped
  #returns two tensorsL image (Nx C X H X W) and new label (N, dtype long).

  images, labels = [] , []
  for img, lbl in subset:
    name = class_names[lbl]
    if name in label_map:
      images.append(img)
      labels.append(label_map[name])
  return torch.stack(images), torch.as_tensor(labels, dtype =torch.long)

def count_labels_in_batches(data_loader, num_classes, n_show=5):
  """ counts the number of images for each class in every mini batch of data_loader"""
#prints the counts for the first n_show batches, the average count per batch and the overll percentage of each class across all batches
#returns the numpy array(number of batches x num_classes) with the counts
  batch_counts = []
  for __, y_batch in data_loader:
    counts = torch.bincount(y_batch.view(-1).long().cpu(), minlength=num_classes)
    batch_counts.append(counts.numpy())
  batch_counts =np.array(batch_counts)

  print("Number of batches: ", len(batch_counts))
  for i in range(min(n_show, len(batch_counts))):
    print(" batch %d: %s" %(i, batch_counts[i]))
  print("Average count per batch:", np.round(batch_counts.mean(axis=0),1))
  print("Min /max count per batch:", batch_counts.min(axis=0), "/", batch_counts.max(axis=0))
  print("Percentage of all images:", np.round(100* batch_counts.sum(axis=0)/batch_counts.sum(),1))
  return batch_counts

def channel_mean_std(x):
  """channel mean and Standard deviation of an image tensor"""
  return x.mean(dim=[0,2,3]), x.std(dim = [0,2,3])
