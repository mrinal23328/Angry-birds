import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_absolute_error
import warnings

# Suppress runtime warnings for division by zero
warnings.filterwarnings("ignore")

def load_data(base_path, test_path):
    columns = ['user_id', 'item_id', 'rating', 'timestamp']
    train_data = pd.read_csv(base_path, sep='\t', names=columns, encoding='latin-1')
    test_data = pd.read_csv(test_path, sep='\t', names=columns, encoding='latin-1')
    return train_data, test_data

def create_utility_matrices(data, n_users, n_items):
    R = np.full((n_users, n_items), np.nan)
    for line in data.itertuples():
        R[line.user_id - 1, line.item_id - 1] = line.rating
    
    # Binary mask (1 if rated, 0 else)
    Mask = ~np.isnan(R)
    
    return R, Mask.astype(float)

def compute_biases(train_df, n_users, n_items, reg=10):
    # Simple iterative estimation
    # mu + bu + bi
    mu = train_df['rating'].mean()
    bu = np.zeros(n_users)
    bi = np.zeros(n_items)
    
    # Pre-aggregate
    # IDs are 1-based
    user_groups = train_df.groupby('user_id')
    item_groups = train_df.groupby('item_id')
    
    # 10 iterations for better convergence
    for _ in range(10):
        # Update bu
        # bu = sum(r - mu - bi) / (n + reg)
        for u, group in user_groups:
            idx = u - 1
            # Vectorized sum
            items = group['item_id'].values - 1
            ratings = group['rating'].values
            
            residuals = ratings - mu - bi[items]
            bu[idx] = residuals.sum() / (len(ratings) + reg)
            
        # Update bi
        for i, group in item_groups:
            idx = i - 1
            users = group['user_id'].values - 1
            ratings = group['rating'].values
            
            residuals = ratings - mu - bu[users]
            bi[idx] = residuals.sum() / (len(ratings) + reg)
            
    return mu, bu, bi

def user_based_predict_vectorized_residuals(R_res, Mask, shrinkage=0, amplification=1.0, z_score=True):
    # R_res are residuals (centered). 
    n_users, n_items = R_res.shape
    
    if z_score:
        user_stds = np.nanstd(R_res, axis=1).reshape(-1, 1)
        user_stds[user_stds == 0] = 1.0
        user_stds = np.nan_to_num(user_stds, nan=1.0)
        R_norm = R_res / user_stds
    else:
        R_norm = R_res
        user_stds = np.ones((n_users, 1))
        
    R_norm = np.nan_to_num(R_norm)
    
    sim_matrix = cosine_similarity(R_norm)
    np.fill_diagonal(sim_matrix, 0)
    
    sim_matrix[sim_matrix < 0] = 0
    
    # Significance Weighting (Shrinkage)
    if shrinkage > 0:
        intersection = Mask.dot(Mask.T)
        weight_factor = intersection / (intersection + shrinkage)
        sim_matrix = sim_matrix * weight_factor

    if amplification != 1.0:
        sim_matrix = np.power(sim_matrix, amplification)
    
    # Predict Residual
    numerator = sim_matrix.dot(R_norm) # Normalized Weighted Sum
    denominator = np.abs(sim_matrix).dot(Mask)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        pred_z = numerator / denominator
    
    pred_z = np.nan_to_num(pred_z)
    
    # De-normalize (if z-scored)
    prediction_res = pred_z * user_stds
    
    return prediction_res

def item_based_predict_vectorized_residuals(R_res, Mask, shrinkage=0, amplification=1.0, use_jaccard=False, jaccard_amp=1.0):
    n_users, n_items = R_res.shape
    
    R_filled = np.nan_to_num(R_res)
    
    sim_matrix = cosine_similarity(R_filled.T)
    np.fill_diagonal(sim_matrix, 0)
    
    sim_matrix[sim_matrix < 0] = 0
    
    # Calculate Common Counts (Intersection)
    intersection = Mask.T.dot(Mask)
    
    if use_jaccard:
        # Union = Count(A) + Count(B) - Intersection(A,B)
        item_counts = np.sum(Mask, axis=0).reshape(-1, 1) # (n_items, 1)
        # Broadcast: (N,1) + (1,N) = (N,N) matrix of Sums
        union = item_counts + item_counts.T - intersection
        
        # Avoid div by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            jaccard = intersection / union
        jaccard = np.nan_to_num(jaccard)
        
        if jaccard_amp != 1.0:
            jaccard = np.power(jaccard, jaccard_amp)
            
        sim_matrix = sim_matrix * jaccard

    if shrinkage > 0:
        weight_factor = intersection / (intersection + shrinkage)
        sim_matrix = sim_matrix * weight_factor
    
    if amplification != 1.0:
        sim_matrix = np.power(sim_matrix, amplification)
    
    numerator = R_filled.dot(sim_matrix) # Weighted Sum of Residuals
    denominator = Mask.dot(np.abs(sim_matrix))
    
    with np.errstate(divide='ignore', invalid='ignore'):
         prediction_res = numerator / denominator
         
    prediction_res = np.nan_to_num(prediction_res)
    
    return prediction_res

def get_predictions_combined(u_res, i_res, test_df, mu, bu, bi, alpha=0.5):
    users = test_df['user_id'].values - 1
    items = test_df['item_id'].values - 1
    
    # 1. Base Prediction
    # Vectorized Baseline
    b_u = bu[users]
    b_i = bi[items]
    base_preds = mu + b_u + b_i
    
    # 2. CF Residual Prediction
    # Look up from matrices
    u_pred_res = u_res[users, items]
    i_pred_res = i_res[users, items]
    
    # Hybrid Residual
    h_res = alpha * u_pred_res + (1 - alpha) * i_pred_res
    
    # Final
    final_preds = base_preds + h_res
    
    return final_preds, test_df['rating'].values

def calculate_nmae(predictions, true_values):
    # Handle possible NaNs in predictions just in case
    mask = ~np.isnan(predictions)
    mae = mean_absolute_error(true_values[mask], predictions[mask])
    return mae / 4.0

def main():
    print("Running Optimized Hybrid Recommender on 5-Fold Cross Validation...")
    
    # Best Hyperparameters found via tuning
    reg = 10
    u_conf = {'shrinkage': 100, 'amplification': 2.0, 'z_score': True}
    i_conf = {'shrinkage': 0, 'amplification': 1.8, 'use_jaccard': True, 'jaccard_amp': 1.0}
    best_alpha = 0.33
    
    suffixes = ['u1', 'u2', 'u3', 'u4', 'u5']
    nmaes = []
    
    print("-" * 60)
    print(f"{'Fold':<10} | {'NMAE':<10}")
    print("-" * 60)
    
    for suffix in suffixes:
        base_file = f'{suffix}.base'
        test_file = f'{suffix}.test'
        train_df, test_df = load_data(base_file, test_file)
        
        # Consistent shape for all folds
        n_users = 943
        n_items = 1682
        
        mu, bu, bi = compute_biases(train_df, n_users, n_items, reg=reg)
        
        R, Mask = create_utility_matrices(train_df, n_users, n_items)
        B = mu + bu.reshape(-1, 1) + bi.reshape(1, -1)
        R_res = np.nan_to_num(R - B) * Mask
        
        u_mat = user_based_predict_vectorized_residuals(R_res, Mask, **u_conf)
        i_mat = item_based_predict_vectorized_residuals(R_res, Mask, **i_conf)
        
        preds, trues = get_predictions_combined(u_mat, i_mat, test_df, mu, bu, bi, best_alpha)
        preds = np.clip(preds, 1, 5)
        nmae = calculate_nmae(preds, trues)
        
        nmaes.append(nmae)
        print(f"{suffix:<10} | {nmae:.4f}")
        
    print("-" * 60)
    print(f"{'Average':<10} | {np.mean(nmaes):.4f}")

if __name__ == "__main__":
    main()
