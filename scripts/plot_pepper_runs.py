import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse,logging
logger = logging.getLogger(__name__)


def ratio_plot(process,
               data1,data2,
               x_tag,y_tag,
               datalabel1,datalabel2,
               title,
               x_title,y_title,
               filename,
               ratio_ymin,ratio_ymax):
    
   # Create a figure with two subplots
   fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 8), height_ratios=[0.8,0.2])

   # Plot the first data set
   ax1.plot(data1[x_tag], data1[y_tag], label=datalabel1)
   ax1.plot(data2[x_tag], data2[y_tag], label=datalabel2)

   # Set log scale for both axes
   ax1.set_xscale("log")
   ax1.set_yscale("log")

   # Set plot title and labels for the first plot
   ax1.set_title(title, fontsize=18)
   ax1.set_ylabel(y_title, fontsize=18)

   # Add legend for the first plot
   ax1.legend(fontsize=18)

   # Calculate the ratio of datalabel1 to datalabel2 for common batch sizes
   common_batch_sizes = set(data1[x_tag]) & set(data2[x_tag])
   common_batch_sizes = sorted(common_batch_sizes)

   if common_batch_sizes:
      ratio_data = []
      for batch_size in common_batch_sizes:
            value1 = data1[data1[x_tag] == batch_size][y_tag].values[0]
            value2 = data2[data2[x_tag] == batch_size][y_tag].values[0]
            ratio = value1 / value2
            ratio_data.append({x_tag: batch_size, f"Ratio ({datalabel1} / {datalabel2})": ratio})

      ratio_df = pd.DataFrame(ratio_data)

      # Plot the ratio in the second subplot
      ax2.plot(ratio_df[x_tag], ratio_df[f"Ratio ({datalabel1} / {datalabel2})"])
      ax2.set_ylim(ratio_ymin,ratio_ymax)

      # Set log scale for the x-axis of the second plot
      ax2.set_xscale("log")

      # Set plot labels for the second plot
      ax2.set_xlabel(x_title, fontsize=18)
      ax2.set_ylabel(f"{datalabel1} / {datalabel2}", fontsize=18)
      # ax2.xaxis.set_ticks(np.hstack((ax2.xaxis.get_ticklocs(), 2)), major=True)

   # Increase font size of tick labels and legends
   ax1.tick_params(which='major',labelsize=16, length=8)
   ax2.tick_params(which='major',labelsize=16, length=8)
   ax1.tick_params(which='minor',length=5)
   ax2.tick_params(which='minor',length=5)
   ax1.grid(which='major',axis='both',visible=True,alpha=0.75)
   ax1.grid(which='minor',axis='y',visible=True,alpha=0.35,linestyle='-.')
   ax2.grid(which='major',axis='both',visible=True)

   # Adjust the spacing between subplots
   plt.tight_layout()

   # Save the plot as a PNG file
   plt.savefig(filename)

   # Close the plot
   plt.close()

def plot_event_generation(csv_kokkos, csv_cuda):
    # Read the CSV files into DataFrames
    df1 = pd.read_csv(csv_kokkos)
    df2 = pd.read_csv(csv_cuda)

    # Sort the data by "batch_size" for each DataFrame
    df_sorted1 = df1.sort_values("batch_size")
    df_sorted2 = df2.sort_values("batch_size")

    # Get unique processes from both DataFrames
    unique_processes = set(df_sorted1["process"].unique()) | set(df_sorted2["process"].unique())

    for process in unique_processes:
        
        # Filter the data for the current process from each DataFrame
        data1 = df_sorted1[df_sorted1["process"] == process]
        data2 = df_sorted2[df_sorted2["process"] == process]
        
        ratio_plot(
            process,
            data1,data2,
            "batch_size","Event generation (per event)",
            "Kokkos","CUDA",
            f"Process: {process}",
            "Batch Size","Event Period [s]",
            f"{process.replace(' ', '_')}_period.png",
            0.8,3
        )
        
        data1['event_rate'] = 1. / data1["Event generation (per event)"]
        data2['event_rate'] = 1. / data2["Event generation (per event)"]

        ratio_plot(
            process,
            data1,data2,
            "batch_size","event_rate",
            "Kokkos","CUDA",
            f"Process: {process}",
            "Batch Size","Event Rate [1/s]",
            f"{process.replace(' ', '_')}_evtrate.png",
            0,2
        )

      #   # Create a figure with two subplots
      #   fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 8), height_ratios=[0.8,0.2])

      #   # Plot the first data set
      #   ax1.plot(data1["batch_size"], data1["Event generation (per event)"], label="Kokkos")
      #   ax1.plot(data2["batch_size"], data2["Event generation (per event)"], label="CUDA")

      #   # Set log scale for both axes
      #   ax1.set_xscale("log")
      #   ax1.set_yscale("log")

      #   # Set plot title and labels for the first plot
      #   ax1.set_title(f"Process: {process}", fontsize=18)
      #   ax1.set_ylabel("Event Period [s]", fontsize=18)

      #   # Add legend for the first plot
      #   ax1.legend(fontsize=18)

      #   # Calculate the ratio of "Kokkos" to "CUDA" for common batch sizes
      #   common_batch_sizes = set(data1["batch_size"]) & set(data2["batch_size"])
      #   common_batch_sizes = sorted(common_batch_sizes)

      #   if common_batch_sizes:
      #       ratio_data = []
      #       for batch_size in common_batch_sizes:
      #           value1 = data1[data1["batch_size"] == batch_size]["Event generation (per event)"].values[0]
      #           value2 = data2[data2["batch_size"] == batch_size]["Event generation (per event)"].values[0]
      #           ratio = value1 / value2
      #           ratio_data.append({"batch_size": batch_size, "Ratio (Kokkos / CUDA)": ratio})

      #       ratio_df = pd.DataFrame(ratio_data)

      #       # Plot the ratio in the second subplot
      #       ax2.plot(ratio_df["batch_size"], ratio_df["Ratio (Kokkos / CUDA)"])
      #       ax2.set_ylim(0.8,3)

      #       # Set log scale for the x-axis of the second plot
      #       ax2.set_xscale("log")

      #       # Set plot labels for the second plot
      #       ax2.set_xlabel("Batch Size", fontsize=18)
      #       ax2.set_ylabel("Kokkos / CUDA", fontsize=18)
      #       # ax2.xaxis.set_ticks(np.hstack((ax2.xaxis.get_ticklocs(), 2)), major=True)

      #   # Increase font size of tick labels and legends
      #   ax1.tick_params(which='major',labelsize=16, length=8)
      #   ax2.tick_params(which='major',labelsize=16, length=8)
      #   ax1.tick_params(which='minor',length=5)
      #   ax2.tick_params(which='minor',length=5)
      #   ax1.grid(which='major',axis='both',visible=True,alpha=0.75)
      #   ax1.grid(which='minor',axis='y',visible=True,alpha=0.35,linestyle='-.')
      #   ax2.grid(which='major',axis='both',visible=True)

      #   # Adjust the spacing between subplots
      #   plt.tight_layout()

      #   # Save the plot as a PNG file
      #   plt.savefig(f"{process.replace(' ', '_')}_period.png")

      #   # Close the plot
      #   plt.close()

import glob
import itertools
from pptx import Presentation
from pptx.util import Inches

def create_ppt_from_images(glob_string, output_file):
    # Get a list of PNG files matching the glob string
    image_files = sorted(glob.glob(glob_string))
    
    # Calculate the number of images per slide (4 images in a 2x2 grid)
    images_per_slide = 4
    num_slides = len(image_files) // images_per_slide
    
    # Create a new PowerPoint presentation
    presentation = Presentation()
    
    # Iterate over the number of slides needed
    for slide_num in range(num_slides):
        # Create a new slide
        slide_layout = presentation.slide_layouts[6]  # Layout for a blank slide
        slide = presentation.slides.add_slide(slide_layout)

        # Get the image files for the current slide
        start_index = slide_num * images_per_slide
        end_index = start_index + images_per_slide
        current_image_files = image_files[start_index:end_index]
        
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
                # Add an image placeholder to the slide
                slide.shapes.add_picture(image_file, left, top, width=image_width, height=image_height)
    
    # Save the PowerPoint presentation
    presentation.save(output_file)




def main():
   ''' simple starter program that can be copied for use when starting a new script. '''
   logging_format = '%(asctime)s %(levelname)s:%(name)s:%(message)s'
   logging_datefmt = '%Y-%m-%d %H:%M:%S'
   logging_level = logging.INFO
   
   parser = argparse.ArgumentParser(description='')
   parser.add_argument('-i','--input',help='input csv file',default='pepper_runs.csv')

   parser.add_argument('--debug', dest='debug', default=False, action='store_true', help="Set Logger to DEBUG")
   parser.add_argument('--error', dest='error', default=False, action='store_true', help="Set Logger to ERROR")
   parser.add_argument('--warning', dest='warning', default=False, action='store_true', help="Set Logger to ERROR")
   parser.add_argument('--logfilename',dest='logfilename',default=None,help='if set, logging information will go to file')
   args = parser.parse_args()

   if args.debug and not args.error and not args.warning:
      logging_level = logging.DEBUG
   elif not args.debug and args.error and not args.warning:
      logging_level = logging.ERROR
   elif not args.debug and not args.error and args.warning:
      logging_level = logging.WARNING

   logging.basicConfig(level=logging_level,
                       format=logging_format,
                       datefmt=logging_datefmt,
                       filename=args.logfilename)
   

   a = "/home/jchilders/git/pepper/build_v100/"
   b = "/home/jchilders/git/pepper_unchanged/build_v100/"
   a = "/home/jchilders/git/pepper/build_skylake8180/"
   # b = "/home/jchilders/git/pepper_unchanged/build_v100/pepper_diagnostics_afterRNG/"
   plot_event_generation(a + args.input,b + args.input)

   create_ppt_from_images("*.png","pepper_runs.pptx")

if __name__ == "__main__":
   main()