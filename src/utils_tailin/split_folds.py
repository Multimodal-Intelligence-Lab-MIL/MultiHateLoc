import numpy as np

def load_labels(label_path):
    labels = {}
    with open(label_path, 'r') as f:
        for line in f:
            video_id, label = line.strip().split(',')
            labels[video_id] = int(label)
    return labels

def split_folds(label_path, fold_details_path, output_dir):
    labels = load_labels(label_path)

    fold_details = np.load(fold_details_path, allow_pickle=True)

    for fold_idx in range(len(fold_details)):
        train_ids = fold_details['Fold_' + str(fold_idx+1)]['train'][0]
        test_ids = fold_details['Fold_' + str(fold_idx+1)]['test'][0]
        val_ids = fold_details['Fold_' + str(fold_idx+1)]['val'][0]

        train_path = f"{output_dir}/fold{fold_idx+1}_train.txt"
        with open(train_path, 'w') as f:
            for video_id in train_ids:
                feature_type = 'vit'
                video_full_id = video_id + '_' + feature_type
                if video_full_id in labels.keys():
                    f.write(f"{video_full_id},{labels[video_full_id]}\n")

        test_path = f"{output_dir}/fold{fold_idx+1}_test.txt"
        with open(test_path, 'w') as f:
            for video_id in test_ids:
                feature_type = 'vit'
                video_full_id = video_id + '_' + feature_type
                if video_full_id in labels.keys():
                    f.write(f"{video_full_id},{labels[video_full_id]}\n")

        val_path = f"{output_dir}/fold{fold_idx+1}_val.txt"
        with open(val_path, 'w') as f:
            for video_id in val_ids:
                feature_type = 'vit'
                video_full_id = video_id + '_' + feature_type
                if video_full_id in labels.keys():
                    f.write(f"{video_full_id},{labels[video_full_id]}\n")

if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default="data/HateMM")
    parser.add_argument("--fold_details", default="data/HateMM/allFoldDetails.npy")
    parser.add_argument("--output_dir", default="data/HateMM/folds")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    split_folds(os.path.join(args.dataset_dir, "label.txt"), args.fold_details, args.output_dir)
