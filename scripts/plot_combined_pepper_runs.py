import pandas as pd
import math
import matplotlib.pyplot as plt

pd.options.display.float_format = '{:,g}'.format

def analyze_csv_files(filenames, labels, output_filename):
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
   combined_df = pd.concat(all_data)
   combined_df.reset_index(inplace=True)
   # combined_df.fillna(0,inplace=True)
   by_process = combined_df.groupby('process')

   for process_name, df_proc in by_process:
      print(process_name)
      by_label = df_proc.groupby('label')
      minval = by_label['Event generation (per event)'].min()
      # print(minval.index.to_list())
      minidx = by_label['Event generation (per event)'].idxmin(skipna=True)
      # print(minidx)

      print(df_proc.loc[minidx][['label','batch_size','Event generation (per event)']])
      # print(df_proc[df_proc["label"] == "MI250"][['label','batch_size','Event generation (per event)']])
      # minvalues = {}
      # for idx in minidx:
      #    if not math.isnan(idx):
      #       print(df_proc.loc[idx]['label'],df_proc.loc[idx]['batch_size'],df_proc.loc[idx]['Event generation (per event)'])
      #       minvalues[df_proc.loc[idx]['label']] = df_proc.loc[idx]['batch_size']
      
      bars = plt.bar(minval.index.to_list(), minval.values)
      plt.xlabel('Computing Architecture', fontsize=18)
      plt.ylabel('event generation (per event)', fontsize=18)
      plt.title(process_name, fontsize=18)

      ax = plt.gca()
      ax.set_yscale('log')
      ax.tick_params(which='major',labelsize=16, length=8)
      ax.tick_params(which='minor',length=5)
      ax.grid(which='major',axis='y',visible=True,alpha=0.75)
      ax.grid(which='minor',axis='y',visible=True,alpha=0.35,linestyle='-.')

      plt.tight_layout()

      # Add the values above the bars
      for bar, value in zip(bars, df_proc.loc[minidx]['batch_size']):
         x = bar.get_x() + bar.get_width() / 2
         y = bar.get_height()
         ax.text(x, y, value, ha='center', va='bottom', fontsize=10)


      tmp_output_filename = output_filename.replace('.png','')
      tmp_output_filename = tmp_output_filename + '_' + process_name.replace(' ','_') + '.png'
      print('saving: ',tmp_output_filename)
      plt.savefig(tmp_output_filename)
      plt.close("all")


if __name__ == "__main__":
   filenames = [
      "/home/jchilders/git/pepper/build_skylake8180/pepper_runs.csv",
      "/home/jchilders/git/pepper/build_v100/pepper_runs.csv",
      "/home/jchilders/git/pepper/build_a100/pepper_runs.csv",
      "/home/jchilders/git/pepper/build_mi250/pepper_runs.csv",
   ]
   labels = ["2xSkylake8180", "V100", "A100", "MI250"]

   fig = analyze_csv_files(filenames, labels, "output.png")
