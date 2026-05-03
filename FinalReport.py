import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
from datetime import timedelta
from sklearn.utils import resample
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix

#As mentioned in my report, I need to modify the standard paysim data to better reflect the problem
#I'm trying to solve (source to pay issues).

#this function will transform the paysim data set into something that resembles "source to pay" transactions
def base_transformations(file_path):
    print("Loading data...")
    df = pd.read_csv(file_path, nrows=500000) #limiting b/c the data set is too large to process entirely

    print("Transforming data...")
    s2p_df = pd.DataFrame()
    #apply simple renaming where applicable
    s2p_df['Transaction_ID'] = df.index
    s2p_df['Invoice_Amount'] = df['amount']
    s2p_df['Vendor_ID'] = df['nameDest']
    s2p_df['Cost_Center'] = df['nameOrig']

    #set up a temp variable to help map tran types from Paysim set to useful "source to pay" tran types
    type_mapping = {
        'PAYMENT': 'IT Hardware',
        'TRANSFER': 'Consulting Services',
        'CASH_OUT': 'Raw Materials',
        'DEBIT': 'Office Supplies',
        'CASH_IN': 'Logistics and Freight'
    }

    #apply the temp mapping variable
    s2p_df['Material_Group'] = df['type'].map(type_mapping)

    #the amounts in the paysim data are too erratic, so we have to create some baseline contract pricing.  Otherwise,
    #our data set will have so much variance that it will fail to identify anything as an anomaly.
    contract_prices = { #create map of standard prices by material group
        'IT Hardware': 1200.00,
        'Consulting Services': 250.00,
        'Raw Materials': 45.00,
        'Office Supplies': 12.50,
        'Logistics and Freight': 500.00
    }

    #map prices to the data set
    s2p_df['Contract_Price'] = s2p_df['Material_Group'].map(contract_prices)

    #here I'm intentionally adding a bit of variance (+/- 1%) to simulate taxes/shipping differences, which prevents
    #the GMM covariance matrix from collapsing to absolute zero (as it would if all values were the same)
    np.random.seed(68)
    noise = np.random.normal(1.0, 0.01, size=len(s2p_df))
    s2p_df['Unit_Price'] = (s2p_df['Contract_Price'] * noise).round(2)

    #the paysim dataset doesn't have a notion of "quantity," so we need to
    #reverse engineer the quantity from the given invoice amount and the calculated unit price amount above
    s2p_df['Quantity'] = (s2p_df['Invoice_Amount'] / s2p_df['Unit_Price']).apply(np.ceil)

    #recalculate the invoice total so that it exactly equals price * quantity
    s2p_df['Invoice_Amount'] = (s2p_df['Unit_Price'] * s2p_df['Quantity']).round(2)

    #drop the temp column as it's not needed anymore
    s2p_df = s2p_df.drop(columns=['Contract_Price'])

    #the paysim set has no useful notion of tran date, so the "step" field (which we will assume to represent
    #hours after Jan 1, 2023) needs to be converted into a proper date for our analysis
    base_date = pd.to_datetime('2023-01-01')
    s2p_df['Transaction_Date'] = base_date + pd.to_timedelta(df['step'], unit='h')

    #again, paysim is missing net/payment terms, so we'll just randomly pick between 30/60/90 days payable
    s2p_df['Payment_Terms_Days'] = np.random.choice([30, 60, 90], size=len(s2p_df))

    s2p_df['synthetic_flag'] = False  #initialize all normal (non-synthesized anomaly) data as False

    #this is just a clean-up step: we can drop any rows with a zero invoice amount
    s2p_df = s2p_df[s2p_df['Invoice_Amount'] > 0]

    print("Loading and Transformation done")
    return s2p_df


#This function will split big invoices into smaller ones, as this is a common tactic in the real world
#to circumvent approval thresholds. This is an example of me injecting anomalies into the data.
def split_invoices(data, num_cases=500, splits=3, large_threshold=5000): #split invoices into "splits" # of sub-invoices

    anomalies = []

    #find a sample (500 as default) of large invoices to split
    large_invoices = data[data['Invoice_Amount'] > large_threshold].sample(n=num_cases, random_state=68)

    for _, row in large_invoices.iterrows():
        split_amount = round(row['Invoice_Amount'] / splits, 2)

        #here we actually have to manufacture the new rows of data for the smaller invoices we're creating
        for i in range(splits):
            new_row = row.copy()
            new_row['Transaction_ID'] = f"SPLIT_{row['Transaction_ID']}_{i + 1}" #give it a new/unique TransID
            new_row['Invoice_Amount'] = split_amount
            new_row['Transaction_Date'] += timedelta(hours=np.random.randint(1, 48)) #perturb the timestamp slightly
            new_row['synthetic_flag'] = True  #flag the data as being synthetic/manufactured

            anomalies.append(new_row)

    #need to drop the original large invoices since we've accounted for them with the splits we created
    data_without_originals = data.drop(large_invoices.index)

    return data_without_originals, pd.DataFrame(anomalies)


#This function will simulate another type of issue known as "price creeping" which is where a vendor subtly
#inflates the unit price of a specific material over standard/contracted rates.
def inject_price_creeping(data, target_vendors=['test'], inflation_rate=1.04):

    #filter to target set of transactions based on parameters
    target_transactions = data[(data['Vendor_ID'].isin(target_vendors))].copy()

    #sample the target transactions where we want to add price creep
    anomalies = target_transactions.sample(frac=0.15, random_state=68)

    #apply the price creep, then be sure to re-calculate the invoice amount
    anomalies['Unit_Price'] = (anomalies['Unit_Price'] * inflation_rate).round(2)
    anomalies['Invoice_Amount'] = (anomalies['Unit_Price'] * anomalies['Quantity']).round(2)

    #give it a new/unique TransID
    anomalies['Transaction_ID'] = anomalies['Transaction_ID'].astype(str) + "_CREEP"
    anomalies['synthetic_flag'] = True  #flag the data as being synthetic/manufactured

    return anomalies


#main function to drive execution
if __name__ == "__main__":
    ############
    #variables and debug/test flags
    ############
    file_path = 'data/PS_20174392719_1491204439457_log.csv'
    show_BIC = False #determine if BIC curve is calculated/shown or not
    show_cumulative_variance= False #determine if PCA cumulative variance curve is calculated/shown or not
    show_result_details = True
    debug = False #general debug flag, used in various places for printing out values
    log_prob_threshold_for_review = 0.5 #only flag this percentage of most anomalous activity for review
    num_invoices_to_split = 500 #number of invoices to break into sub-invoices when synthesizing anomaly data
    ways_to_split = 3 #how many sub-invoices to break each invoice into
    invoice_split_threshold = 5000 #minimum size of an invoice to be considered for breaking into sub-invoices
    vendors_to_consider = 50 #number of top vendors to consider for synthesizing price creep anomalies
    price_creep_amount = 1.04 #amount to inflate invoice when synthesizing price creep anomalies
    num_bootstrap_iterations = 50 #to be used later in bootsrapping
    num_clusters_to_evaluate = 15 #to be used later in (optional) BIC analysis
    num_clusters_to_use = 5 #the actual optimal number of clusters to use for GMM (as derived from elbow chart)
    variance_to_capture = 0.95 #cumulative variance to capture for PCA

    ############
    #apply base transformations
    ############
    s2p_dataset = base_transformations(file_path)


    ############
    #generate/insert simulated anomalies
    ############
    #find the most common vendors (which will be sampled from to synthesize price creep anomalies)
    top_vendors = s2p_dataset['Vendor_ID'].value_counts().head(vendors_to_consider).index.tolist()

    #generate anomalies using functions above
    s2p_dataset, splitting_anomalies = split_invoices(s2p_dataset, num_cases=num_invoices_to_split, splits=ways_to_split, large_threshold=invoice_split_threshold)
    creeping_anomalies = inject_price_creeping(s2p_dataset, target_vendors=top_vendors, inflation_rate=price_creep_amount)
    #append the synthetic/created anomalies to the original data set
    final_dataset = pd.concat([s2p_dataset, splitting_anomalies, creeping_anomalies], ignore_index=True)
    #shuffle up the data so that all the anomalies don't show up at the end of the data set
    final_dataset = final_dataset.sample(frac=1, random_state=68).reset_index(drop=True)


    ############
    #create new features (since some raw columns will need to be dropped)
    ############
    #sort data by vendor to calculate time differences
    final_dataset = final_dataset.sort_values(['Vendor_ID', 'Transaction_Date'])

    #create new feature "hours_since_last_invoice," with hope that GMM will flag rows where # is unusually close to 0
    final_dataset['Hours_Since_Last_Invoice'] = final_dataset.groupby('Vendor_ID')['Transaction_Date'].diff().dt.total_seconds() / 3600
    final_dataset['Hours_Since_Last_Invoice'] = final_dataset['Hours_Since_Last_Invoice'].fillna(720) #default to 30 days for first-time invoices

    #find vendor's average unit price for a material then use it to create new feature "price_variance_ratio"
    vendor_baselines = final_dataset.groupby(['Vendor_ID', 'Material_Group'])['Unit_Price'].transform('mean')
    final_dataset['Price_Variance_Ratio'] = final_dataset['Unit_Price'] / vendor_baselines

    #handle divide by zero errors, replacing them with a default ratio value of 1
    final_dataset['Price_Variance_Ratio'] = final_dataset['Price_Variance_Ratio'].replace([np.inf, -np.inf],np.nan).fillna(1.0)

    #re-shuffle data
    final_dataset = final_dataset.sample(frac=1, random_state=68).reset_index(drop=True)


    ############
    #prep steps below for PCA/GMM/evaluation steps later
    ############
    #get true values for F1 scoring later
    y_hidden_flags = final_dataset['synthetic_flag'].values
    #drop the flag and identifying columns so the model is blind
    X_features_only = final_dataset.drop(columns=[
        'Transaction_ID', #drop because not a feature
        'Transaction_Date', #drop because not a feature
        'synthetic_flag', #have to drop to ensure model is blind
        'Vendor_ID',  #have to drop this or the scale blows up during one-hot encoding and everything crashes
        'Cost_Center'  #have to drop this or the scale blows up during one-hot encoding and everything crashes
    ])
    #one-hot encode the categorical variables
    X_ready_for_pca = pd.get_dummies(X_features_only, drop_first=True)


    ############
    #dimensionality reduction with PCA
    ############
    #standardize the data (need to do this for PCA)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_ready_for_pca)
    #run PCA to capture 95% of variance
    pca = PCA(n_components=variance_to_capture, svd_solver='full')
    #now transform the high-dimensional data into the low-dimensional subspace we just developed
    X_pca = pca.fit_transform(X_scaled)
    if debug:
        print(f"original dimensions: {X_ready_for_pca.shape[1]}")
        print(f"reduced dimensions: {pca.n_components_}")


    ############
    #perform anomaly detection with GMM using optimal number of clusters found above
    ############
    #initialize the GMM
    #note that I've hardcoded the number of clusters based on the "elbow chart" generated above
    gmm = GaussianMixture(n_components=num_clusters_to_use, covariance_type='full', random_state=68)

    #I need some sort of value to base the anomaly detection threshold off of - this is the % of synthetic anomalies in
    #the set
    anomaly_rate = (sum(y_hidden_flags) / len(y_hidden_flags)) * 100

    bootstrapped_f1_scores = []

    #bootstrap (using however many iterations specified by variable above)
    for i in range(num_bootstrap_iterations):
        if i % 10 == 0: #just periodically print out a status update to make sure its working
            print(f"Processing bootstrapping iteration {i}...")
        #re-sample with replacement
        X_boot, y_boot_hidden = resample(X_ready_for_pca, y_hidden_flags, random_state=i)

        #scale in prep for PCA
        X_boot_scaled = scaler.fit_transform(X_boot)

        #use existing pca and gmm models to fit
        X_pca_boot = pca.fit_transform(X_boot_scaled)
        gmm.fit(X_pca_boot)

        #generate log probabilities for each transaction, determine anomaly threshold
        log_probs = gmm.score_samples(X_pca_boot)
        threshold = np.percentile(log_probs, log_prob_threshold_for_review) #threshold for what constitutes an "anomaly"

        #actually flag anomalies (1 if anomaly, 0 if normal)
        predictions = (log_probs < threshold).astype(int)

        #calculate F1 values
        f1 = f1_score(y_boot_hidden.astype(int), predictions)

        #store results
        bootstrapped_f1_scores.append(f1)

    #calculate the F1 scores for 95% confidence interval
    f1_lower = np.percentile(bootstrapped_f1_scores, 2.5)
    f1_upper = np.percentile(bootstrapped_f1_scores, 97.5)


    ############
    #print summary of results
    ############
    if show_result_details:
        #show confidence interval for F1-scores
        print(f"95% Confidence Interval for F1-Score: [{f1_lower:.3f}, {f1_upper:.3f}]")
        print("")

        #generate final predictions on the whole dataset using the dynamic threshold
        final_gmm = GaussianMixture(n_components=num_clusters_to_use, covariance_type='full', random_state=68)
        final_gmm.fit(X_pca)
        final_log_probs = final_gmm.score_samples(X_pca)

        #final_threshold = np.percentile(final_log_probs, anomaly_rate)
        final_threshold = np.percentile(final_log_probs, log_prob_threshold_for_review) #threshold for what constitutes an "anomaly"

        final_predictions = (final_log_probs < final_threshold).astype(int)

        #get values from confusion matrix
        true_neg, false_pos, false_neg, true_pos = confusion_matrix(y_hidden_flags, final_predictions).ravel()

        #calculate business metrics
        total_anomalies_in_data = true_pos + false_neg
        total_normal_in_data = true_neg + false_pos
        total_invoices_flagged = true_pos + false_pos

        catch_rate = (true_pos / total_anomalies_in_data) * 100
        false_alarm_rate = (false_pos / total_normal_in_data) * 100
        auditor_hit_rate = (true_pos / total_invoices_flagged) * 100 if total_invoices_flagged > 0 else 0

        #print results
        if debug:
            print(f"false positives: {false_pos}")
            print(f"false negatives: {false_neg}")
            print(f"true positives: {true_pos}")
            print(f"true negatives: {true_neg}")
        print(f"Total Transactions Reviewed: {len(final_predictions):,}")
        print(f"Total Synthetic Leakage Injected: {total_anomalies_in_data:,}")
        print(f"Catch Rate (Recall):")
        print(f"The model successfully caught {true_pos:,} out of {total_anomalies_in_data:,} instances of leakage.")
        print(f"-> {catch_rate:.2f}% of all profit leakage was identified.")
        print("")
        print(f"False Alarm Rate (FPR):")
        print(f"Out of {total_normal_in_data:,} normal invoices, it accidentally flagged {false_pos:,}.")
        print(f"-> Only {false_alarm_rate:.3f}% of normal business activity triggered a false alarm.")
        print("")
        print(f"Auditor Hit Rate (Precision):")
        print(f"The model generated a final review list of {total_invoices_flagged:,} suspicious invoices.")
        print(f"-> {auditor_hit_rate:.2f}% of the invoices handed to an auditor were actual leakage.")


    #everything below can be toggled with debug/test flags.  I use this code to review elbow charts
    #and generate plots for my report

    ############
    #find optimal number of clusters for GMM using BIC
    ############
    # check from 1 to num_clusters_to_evaluate
    if show_BIC:
        n_components_range = range(1, num_clusters_to_evaluate + 1)
        bic_scores = []

        # loop through and calculate BIC for each K number of clusters
        for n in n_components_range:
            # initialize and fit the GMM
            gmm = GaussianMixture(n_components=n, covariance_type='full', random_state=68)
            gmm.fit(X_pca)
            # calculate BIC using in-built .bic function and append to list of results
            bic_scores.append(gmm.bic(X_pca))

        # find optimal number of clusters k
        optimal_index = np.argmin(bic_scores)
        optimal_k = n_components_range[optimal_index]

        # plot this out so I can include it in my report
        plt.figure(figsize=(8, 5))
        plt.plot(n_components_range, bic_scores, marker='o', linestyle='--', color='b')
        plt.xlabel('Number of Clusters (K)')
        plt.ylabel('BIC Score')
        plt.title('BIC vs. Number of Clusters')
        plt.legend()
        plt.grid(True)
        plt.show()


    ############
    #plot cumulative variance from PCA
    ############
    if show_cumulative_variance:
        #extract explained variance from model
        variance_ratios = pca.explained_variance_ratio_

        #calc cumulative sum of variances
        cumulative_variance = np.cumsum(variance_ratios)

        #initialize data for x-axis (number of components, starting from 1)
        n_components = np.arange(1, len(cumulative_variance) + 1)

        #initialize plot
        plt.figure(figsize=(10, 6))

        #plot the cumulative variance curve
        plt.plot(n_components, cumulative_variance, marker='o', linestyle='-', color='b', linewidth=2, markersize=6)

        #draw the threshold for variance to capture
        threshold = variance_to_capture
        #find the exact number of components that crossed the threshold
        optimal_components = pca.n_components_

        #plot a horizontal line depicting the threshold
        plt.axhline(y=threshold, color='r', linestyle='--', label=f'{threshold * 100}% Variance Threshold')

        #plot a vertical line showing how many components it took to get to threshold
        plt.axvline(x=optimal_components, color='g', linestyle=':',label=f'Optimal Components: {optimal_components}')

        #formatting
        plt.title('PCA: Cumulative Explained Variance', fontsize=14, fontweight='bold')
        plt.xlabel('Number of Principal Components', fontsize=12)
        plt.ylabel('Cumulative Explained Variance', fontsize=12)
        plt.ylim([0.0, 1.05])
        plt.xticks(n_components)
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        #save and display plot
        plt.savefig('PCA_Variance_Plot.png', dpi=300)
        plt.show()