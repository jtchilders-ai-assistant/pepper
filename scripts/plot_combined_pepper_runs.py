import pandas as pd
import math
import matplotlib.pyplot as plt

pd.options.display.float_format = '{:,g}'.format

def analyze_csv_files(filenames, labels, image_filename_base, output_csv):
   """
   This function takes a list of filenames to CSV files, a list of file labels that correspond to each CSV file, and an output filename for the PNG.
   The CSV files contain many measurements of the "Event generation (per event)" for different physics processes and each file corresponds to a different computing architecture.
   The function iterates over a zip of the CSV file and labels, converts the CSV to a pandas dataframe, then adds the label as a column.
   These dataframes can all be concatenated together.
   Finally, the function saves one PNG file for each physics process containing a bar of the minimum "Event generation (per event)" achieved by each computing architecture.
   The input labels can be used on the x-axis.
   """
   all_data = []
   for filename, label in zip(filenames, labels):
      df = pd.read_csv(filename)
      df['label'] = label
      all_data.append(df)
   combined_df = pd.concat(all_data,ignore_index=True)
   combined_df.reset_index(inplace=True)
   combined_df['evt_rate'] = 1. / combined_df['Event generation (per event)']
   combined_df.to_csv(output_csv,index=False)
   # combined_df.fillna(0,inplace=True)
   by_process = combined_df.groupby('process')

   for process_name, df_proc in by_process:
      print(process_name)
      by_label = df_proc.groupby('label')
      y_tag = 'evt_rate' # or 'Event generation (per event)'
      y_label = "Event Rate [1/s]" # or "Event Period [s]"
      if 'rate' in y_tag.lower():
         extrememval = by_label[y_tag].max()
         extreme_idx = by_label[y_tag].idxmax(skipna=True)
      elif 'generation' in y_tag.lower():
         extrememval = by_label[y_tag].min()
         extreme_idx = by_label[y_tag].idxmin(skipna=True)

      print(df_proc.loc[extreme_idx][['label','batch_size',y_tag]])
      
      bars = plt.bar(extrememval.index.to_list(), extrememval.values)
      plt.xlabel('Computing Architecture', fontsize=18)
      plt.ylabel(y_label, fontsize=18)
      plt.title(process_name, fontsize=18)

      ax = plt.gca()
      ax.set_yscale('log')
      ax.tick_params(which='major',labelsize=16, length=8)
      ax.tick_params(which='minor',length=5)
      ax.grid(which='major',axis='y',visible=True,alpha=0.75)
      ax.grid(which='minor',axis='y',visible=True,alpha=0.35,linestyle='-.')

      plt.tight_layout()

      # Add the values above the bars
      for bar, value in zip(bars, df_proc.loc[extreme_idx]['batch_size']):
         x = bar.get_x() + bar.get_width() / 2
         y = bar.get_height()
         ax.text(x, y, value, ha='center', va='bottom', fontsize=10)


      tmp_output_filename = image_filename_base + '_' + process_name.replace(' ','_') + '.png'
      print('saving: ',tmp_output_filename)
      plt.savefig(tmp_output_filename)
      plt.close("all")


def plot_event_rate(filename, output_filename):
    # Load the data
    df = pd.read_csv(filename)
    
    # Filter data for processes that contain 'g g -> t tb'
    df = df[df['process'].str.contains('g g -> t tb')]
    
    # Get the unique labels and processes
    labels = df['label'].unique()
    processes = df['process'].unique()
    
    # Set the fontsize
    plt.rcParams.update({'font.size': 18})
    
    # Loop over each process
    for process in processes:
        # Create a figure and axis for the plot
        fig, ax = plt.subplots(figsize=(12, 8), dpi=120)
        
        # Set the scale of the y-axis and x-axis to be logarithmic
        ax.set_yscale('log')
        ax.set_xscale('log')
        
        # Loop over each label
        for label in labels:
            # Get the data for this label and process
            df_label_process = df[(df['label'] == label) & (df['process'] == process)]
            
            # If there is no data for this label and process, skip this iteration
            if df_label_process.empty:
                continue
            
            # Sort the data by batch_size
            df_label_process = df_label_process.sort_values(by='batch_size')
            
            # Plot the evt_rate as a function of batch_size for this label and process
            ax.plot(df_label_process['batch_size'], df_label_process['evt_rate'], label=label)
        
        # Add labels and title
        ax.set_xlabel('Batch Size')
        ax.set_ylabel('Event Rate')
        ax.set_title(f'Event Rate as a Function of Batch Size for {process}')
        
        # Add a legend
        ax.legend()
        
        # Save the figure to the output filename, including the process in the filename
        plt.savefig(f'{output_filename}_{process.replace(" ", "_")}.png')
        
def plot_event_rate_bar(filename, output_filename):
    # Load the data
    df = pd.read_csv(filename)
    
    # Filter data for processes that contain 'g g -> t tb'
    df = df[df['process'].str.contains('g g -> t tb')]
    
    # Get the unique labels and processes
    labels = df['label'].unique()
    processes = df['process'].unique()
    
    # Set the fontsize
    plt.rcParams.update({'font.size': 18})
    
    # Sort processes by length
    processes = sorted(processes, key=len)
    
    # Create a figure and axis for the plot
    fig, ax = plt.subplots(figsize=(12, 8), dpi=120)
    
    # Set the scale of the y-axis to be logarithmic
    ax.set_yscale('log')
    
    # Set up bar width
    bar_width = 0.8 / len(labels)
    
    # Color map
    colors = plt.cm.get_cmap('tab10', len(labels))

    # Create a color dictionary for labels
    color_dict = {label: colors(i) for i, label in enumerate(labels)}

    # Loop over each label
    for i, label in enumerate(labels):
        # Loop over each process
        for j, process in enumerate(processes):
            # Get the data for this label and process
            df_label_process = df[(df['label'] == label) & (df['process'] == process)]
            
            # If there is no data for this label and process, skip this iteration
            if df_label_process.empty:
                continue
            print(process,label)
            print(df_label_process[['batch_size','evt_rate','Event generation (per event)']])
            # Plot the max evt_rate as a function of process for this label and process
            ax.bar(j + i * bar_width, df_label_process['evt_rate'].max(), 
                   width=bar_width, color=color_dict[label],
                   label=label if j == 0 else "_nolegend_")
    
    # Add labels and title
   #  ax.set_xlabel('Process')
    ax.set_ylabel('Event Rate [1/s]')
    ax.set_title('Event Rate for Different Labels and Processes')
    
    # Set x ticks
    ax.set_xticks([r + bar_width * (len(labels) / 2) for r in range(len(processes))])
    ax.set_xticklabels(processes, rotation=30, ha='right')

    ax.grid(which='major',axis='both',visible=True,alpha=0.75)
    ax.grid(which='minor',axis='y',visible=True,alpha=0.35,linestyle='-.')
    
    # Add a legend
    ax.legend()
    
    # Save the figure to the output filename
    plt.savefig(f'{output_filename}.png', bbox_inches='tight')
    

   


if __name__ == "__main__":
   filenames = [
      "/home/jchilders/git/pepper/build_skylake8180/pepper_runs.csv",
      "/home/jchilders/git/pepper/build_v100/pepper_runs.csv",
      "/home/jchilders/git/pepper/build_a100/pepper_runs.csv",
      "/home/jchilders/git/pepper/build_mi250/pepper_runs.csv",
   ]
   labels = ["2xSkylake8180", "V100", "A100", "MI250"]

   fig = analyze_csv_files(filenames, labels, "kokkos","combined.csv")

   plot_event_rate("combined.csv","ttbar_evtrate")

   plot_event_rate_bar("combined.csv","label_evtrate")
