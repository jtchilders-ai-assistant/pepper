import argparse
import logging
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_data(data_files,ref_file):
   dfs = []
   for data_file in data_files:
      df = pd.read_csv(data_file)
      df['impl'] = df['label']
      dfs.append(df)
   
   df = pd.read_csv(ref_file)
   df['impl'] = df['label'] + ' (CUDA)'
   dfs.append(df)

   combined_df = pd.concat(dfs)

   processes = combined_df['process'].unique()

   for process in processes:
      process_df = combined_df[combined_df['process'] == process]

      # First figure with "Event Period [s]"
      plt.figure(figsize=(12, 8), dpi=120)
      for label, label_df in process_df.groupby('impl'):
         linestyle='solid'
         if 'CUDA' in label:
            linestyle='dashed'
         plt.plot(label_df['batch_size'], label_df['Event generation (per event)'], label=label,linestyle=linestyle)
      plt.xlabel('batch_size')
      plt.ylabel('Event Period [s]')
      plt.title(process)
      plt.legend()
      plt.xscale('log')
      plt.yscale('log')
      plt.grid(True, which='both', axis='y')
      plt.grid(True, which='major', linestyle='-', alpha=0.7)
      plt.grid(True, which='minor', linestyle='-.', alpha=0.4)
      plt.savefig(os.path.join('plots', f'{process.replace(" ","_").replace("->", "to")}_period.png'))
      plt.close()

      # Second figure with "Event Rate [1/s]"
      plt.figure(figsize=(12, 8), dpi=120)
      for label, label_df in process_df.groupby('impl'):
         linestyle='solid'
         if 'CUDA' in label:
            linestyle='dashed'
         plt.plot(label_df['batch_size'], 1.0/label_df['Event generation (per event)'], label=label,linestyle=linestyle)
      plt.xlabel('batch_size')
      plt.ylabel('Event Rate [1/s]')
      plt.title(process)
      plt.legend()
      plt.xscale('log')
      plt.yscale('log')
      plt.grid(True, which='both', axis='y')
      plt.grid(True, which='major', linestyle='-', alpha=0.7)
      plt.grid(True, which='minor', linestyle='-.', alpha=0.4)
      plt.savefig(os.path.join('plots', f'{process.replace(" ","_").replace("->", "to")}_rate.png'))
      plt.close()

import numpy as np

def plot_max_event_rate(data_files):
   
   dfs = []
   for data_file in data_files:
      df = pd.read_csv(data_file)
      # Calculate event rate
      df['Event Rate [1/s]'] = 1.0/df['Event generation (per event)']
      dfs.append(df)

   combined_df = pd.concat(dfs)
   
   max_rate_df = combined_df.groupby(['process', 'label'])['Event Rate [1/s]'].max().reset_index()

   processes = max_rate_df['process'].unique()
   labels = max_rate_df['label'].unique()

   x = np.arange(len(processes))  # the label locations
   width = 0.8 / len(labels)  # the width of the bars

   fig, ax = plt.subplots(figsize=(12, 8), dpi=120)
   for i, label in enumerate(labels):
      label_df = max_rate_df[max_rate_df['label'] == label]
      ax.bar(x + i * width, label_df['Event Rate [1/s]'], width, label=label)

   # Add some text for labels, title and custom x-axis tick labels, etc.
   ax.set_ylabel('Max Event Rate [1/s]')
   ax.set_title('Max Event Rate by Process and Architecture')
   ax.set_xticks(x)
   ax.set_xticklabels(processes, rotation=35)
   ax.legend()
   ax.set_yscale('log')
   ax.grid(True, which='both', axis='y')
   ax.grid(True, which='major', linestyle='-', alpha=0.7)
   ax.grid(True, which='minor', linestyle='-.', alpha=0.4)
   plt.minorticks_on()
   #  ax.get_yaxis().set_major_formatter(ScalarFormatter())

   fig.tight_layout()
   plt.savefig(os.path.join('plots', 'max_event_rate.png'))
   plt.close()

def compare_implementations(kokkos_filenames, cuda_filename):
   
   # Load the data
   dfs = []
   for data_file in kokkos_filenames:
      df = pd.read_csv(data_file)
      # Calculate event rate
      df['Event Rate [1/s]'] = 1.0/df['Event generation (per event)']
      dfs.append(df)

   df_kokkos = pd.concat(dfs)

   # Load the data
   df_cuda = pd.read_csv(cuda_filename)

   # Ensure CUDA dataframe only contains V100 results
   df_cuda = df_cuda[df_cuda['label'] == 'V100']

   # Get the unique processes
   processes = df_kokkos['process'].unique()

   # Loop over each process
   for process in processes:
      # Get the data for this process
      df_kokkos_process = df_kokkos[df_kokkos['process'] == process]
      df_cuda_process = df_cuda[df_cuda['process'] == process]

      # If there is no data for this process, skip this iteration
      if df_kokkos_process.empty or df_cuda_process.empty:
         continue

      # Get the cross section and its uncertainty for Kokkos and CUDA
      cross_section_kokkos = df_kokkos_process['cross_section'].mean()
      cross_section_cuda = df_cuda_process['cross_section'].mean()
      uncertainty_kokkos = df_kokkos_process['cross_section_uncertainty'].mean()
      uncertainty_cuda = df_cuda_process['cross_section_uncertainty'].mean()

      # Calculate the relative difference and the total uncertainty
      relative_difference = abs(cross_section_kokkos - cross_section_cuda) / cross_section_cuda
      total_uncertainty = (uncertainty_kokkos**2 + uncertainty_cuda**2)**0.5 / cross_section_cuda

      # Check if the relative difference is less than the total uncertainty
      if relative_difference <= total_uncertainty:
         print(f"The cross sections for process '{process:20}' agree statistically; Kokkos: {cross_section_kokkos:8.6g} +- {uncertainty_kokkos:8.6g}; CUDA: {cross_section_cuda:8.6g} +- {uncertainty_cuda:8.6g}")
      else:
         print(f"The cross sections for process '{process:20}' do not agree statistically; Kokkos: {cross_section_kokkos:8.6g} +- {uncertainty_kokkos:8.6g}; CUDA: {cross_section_cuda:8.6g} +- {uncertainty_cuda:8.6g}")


def plot_cross_sections(kokkos_filenames, cuda_filename):
   # Load the CUDA data
   df_cuda = pd.read_csv(cuda_filename)
   df_cuda['implementation'] = 'CUDA (V100)'

   # Load and combine the Kokkos data
   df_kokkos = pd.concat([pd.read_csv(filename) for filename in kokkos_filenames])
   df_kokkos['implementation'] = df_kokkos['label']

   # Combine the data
   df = pd.concat([df_kokkos, df_cuda])

   # Filter out batch sizes in which the cross section was zero
   df = df[df['cross_section'] != 0]

   # Get the unique processes
   processes = df['process'].unique()

   # Loop over each process
   for process in processes:
      # Create a new figure
      plt.figure(figsize=(12, 8), dpi=120)

      # Get the data for this process
      df_process = df[df['process'] == process]

      # Get the unique implementations
      implementations = df_process['implementation'].unique()

      # Loop over each implementation
      for implementation in implementations:
         # Get the data for this implementation
         df_implementation = df_process[df_process['implementation'] == implementation]

         # Sort by batch size
         df_implementation = df_implementation.sort_values('batch_size')

         # Plot the cross section with uncertainty bounds
         if implementation == 'CUDA (V100)':
            plt.errorbar(df_implementation['batch_size'], df_implementation['cross_section'],
                         yerr=df_implementation['cross_section_uncertainty'],
                         fmt='o', color='red', label=implementation)
         else:
            plt.plot(df_implementation['batch_size'], df_implementation['cross_section'], label=implementation)
            plt.fill_between(df_implementation['batch_size'], 
                             df_implementation['cross_section'] - df_implementation['cross_section_uncertainty'], 
                             df_implementation['cross_section'] + df_implementation['cross_section_uncertainty'], alpha=0.2)

      # Add a grid
      plt.grid(which='both')
      plt.minorticks_on()
      plt.grid(which='minor', alpha=0.2, linestyle=':')
      plt.grid(which='major', alpha=0.5)

      # Set log scale
      plt.xscale('log')
      plt.yscale('log')

      # Set the title and labels
      plt.title(process, fontsize=18)
      plt.xlabel('Batch Size', fontsize=18)
      plt.ylabel('Cross Section', fontsize=18)
      plt.legend()

      # Save the figure
      if not os.path.exists('plots'):
         os.makedirs('plots')
      plt.savefig(f'plots/{process.replace(" ", "_").replace("->", "to")}_xs.png', dpi=120)

      # Close the figure to free up memory
      plt.close()


import glob
from pptx import Presentation
from pptx.util import Inches

def create_ppt_from_images(output_file):
   # Get a list of PNG files matching the glob string
   xs_image_files = sorted(glob.glob(os.path.join('plots','*_xs.png')))
   rate_image_files = sorted(glob.glob(os.path.join('plots','*_rate.png')))
   period_image_files = sorted(glob.glob(os.path.join('plots','*_period.png')))
   max_event_rate_file = os.path.join('plots','max_event_rate.png')
   
   # Calculate the number of images per slide (4 images in a 2x2 grid)
   images_per_slide = 4
   num_slides = len(xs_image_files) 
   
   # Create a new PowerPoint presentation
   presentation = Presentation()

   # Add Max Event Rate to one slide

   # Create a new slide
   slide_layout = presentation.slide_layouts[6]  # Layout for a blank slide
   slide = presentation.slides.add_slide(slide_layout)
   slide.shapes.add_picture(max_event_rate_file, Inches(0.25), Inches(0.25), width=Inches(9), height=Inches(7))
   
   # Iterate over the number of slides needed
   for slide_num in range(num_slides):
      # Create a new slide
      slide_layout = presentation.slide_layouts[6]  # Layout for a blank slide
      slide = presentation.slides.add_slide(slide_layout)

      # Get the image files for the current slide
      start_index = slide_num * images_per_slide
      end_index = start_index + images_per_slide
      current_image_files = [xs_image_files[slide_num],None,rate_image_files[slide_num],period_image_files[slide_num]]
      
      # Calculate the dimensions for each image placeholder
      image_width = Inches(4.5)
      image_height = Inches(3.75)
      left_positions = [Inches(0.25), Inches(5.)]
      top_positions = [Inches(0.25), Inches(4.)]
      
      # Iterate over the image files and add them to the slide
      counter = 0
      for left in left_positions:
         for top in top_positions:
               image_file = current_image_files[counter]
               counter += 1
               if image_file is None:
                  continue
               # Add an image placeholder to the slide
               slide.shapes.add_picture(image_file, left, top, width=image_width, height=image_height)
   
   # Save the PowerPoint presentation
   presentation.save(output_file)



def main():
   parser = argparse.ArgumentParser(description='Process and plot performance data.')
   parser.add_argument('-k','--kokkos-files', nargs='+',
                     help='CSV data files from kokkos runs on different architectures to be processed ')
   parser.add_argument('-c','--cuda-file', type=str,
                     help='CSV data file from cuda runs to be processed ')

   args = parser.parse_args()

   # Set up logging
   logging.basicConfig(filename=None, level=logging.INFO,
                     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

   logging.info('Starting to process files: %s', ', '.join(args.kokkos_files))

   plt.rcParams.update({'font.size': 18})

   try:
      plot_data(args.kokkos_files,args.cuda_file)
      plot_max_event_rate(args.kokkos_files)
      compare_implementations(args.kokkos_files,args.cuda_file)
      plot_cross_sections(args.kokkos_files,args.cuda_file)
      create_ppt_from_images("pepper_runs_slides.pptx")
      logging.info('Finished processing files')
   except Exception as e:
      logging.error('Error processing files: %s', str(e))


if __name__ == '__main__':
   main()
