#!/gpfs/jlse-fs0/projects/datascience/parton/conda/2022-03/bin/python
import argparse,logging
import subprocess,time,os,glob
import pandas as pd
logger = logging.getLogger(__name__)


class PepperProcess:
    def __init__(self,proc_id: int,**kwargs) -> None:
        self.config = {
            'process': 'g g -> t tb g g',
            'batch_size': 256000,
            'n_batches': 20,
            'seed': 12345,
            'verbosity': 'info',
            'collision_energy': 14000,
            'use_cached_results': False,
            'diagnostic_output_enabled': True,
            'diagnostic_path': 'pepper_diagnostics',
        }
        self.proc_id = proc_id
        self.dev_id = -1
        self.openmp = False
        self.config.update(kwargs)
        self.config_filename = 'config.ini'
        self.stdout = ''
        self.stderr = ''
        self.return_code = None
        self.start_time = None
        self.end_time = None
        self.parsed_output = None

        if '-> e- e+' in self.config['process']:
            self.config['collision_energy'] = 1000
        
        self.config['diagnostic_path'] += "/" + ("%05d" % proc_id)
        
    
    def write_config_file(self):

        if self.dev_id >= 0:
            self.config_filename = 'config_%03d.ini' % self.dev_id
        
        # Generate the configuration file content
        config_file_content = '''[main]
process = {process}
batch_size = {batch_size}
n_batches = {n_batches}
seed = {seed}
collision_energy = {collision_energy}
verbosity = {verbosity}

[phase_space]
use_cached_results = {use_cached_results}

[dev]
diagnostic_output_enabled = {diagnostic_output_enabled}
diagnostic_path = {diagnostic_path}
    '''.format(**self.config)
        
        # Write the configuration file
        with open(self.config_filename, 'w') as f:
            f.write(config_file_content)
    
    def launch(self) -> subprocess.Popen:
        self.write_config_file()
        # Run the Kokkos application as a subprocess
        subenv = os.environ
        if self.dev_id >= 0:
            subenv['CUDA_VISIBLE_DEVICES'] = str(self.dev_id)
        elif self.openmp:
            subenv['OMP_NUM_THREADS'] = str(self.config['batch_size'])
            subenv['OMP_PROC_BIND'] = 'spread'
            subenv['OMP_PLACES'] = 'threads'
        logger.info("launching pepper process '%s' with dev_id: %d",self.config['process'],self.dev_id)
        self.start_time = time.time()
        self.process = subprocess.Popen(['./src/pepper', self.config_filename],env=subenv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return self.process

    def check(self,run_limit = 600):
        # Check if the process is done
        if self.process.poll() is None:
            # Process is still running
            # check if run limit has been reached
            if time.time() - self.start_time > run_limit:
                self.process.terminate()
                logger.info('killing %d for running too long',self.proc_id)
            else:
                return False, []

        # Get stdout, stderr, and return code
        stdout, stderr = self.process.communicate()
        return_code = self.process.returncode
        self.end_time = time.time()
        self.duration = self.end_time - self.start_time

        self.stdout = stdout
        self.stderr = stderr
        self.return_code = return_code

        self.parse_output()

        # Return True and the results
        return True, [stdout.decode('utf-8'), stderr.decode('utf-8'), return_code]


    #     return result
    def read_timers_csv(csv_filename):
        df = pd.read_csv(csv_filename, skiprows=1, index_col=0, header=None, names=["Task", "Duration [s]"])
        timers_dict = df.to_dict()["Duration [s]"]
        return timers_dict

    def parse_output(self):
        # combine config and output info 
        output = {}

        output.update(self.config)
        output['run_time'] = self.duration
        output['return_code'] = self.return_code
        try:
            timers_filename = glob.glob(self.config['diagnostic_path'] + "/*/timers.csv")[0]
            output.update(PepperProcess.read_timers_csv(timers_filename))
        except:
            logger.warning('failed to get timers.csv for %d',self.proc_id)

        self.parsed_output = output



class DeviceManager:
    def __init__(self,num_concurrent: int) -> None:
        self.num_concurrent = num_concurrent
        self.available_devices = list(range(num_concurrent))
    def append(self,process: PepperProcess):
        index = self.available_devices.pop()
        process.dev_id = index
    def pop(self,process: PepperProcess):
        self.available_devices.append(process.dev_id)

# from ChatGPT
class DataLogger:
    def __init__(self, filename):
        self.filename = filename
        self.dataframe = None

    def append(self, data_dict):
        # If dataframe is not yet initialized, create a new one
        if self.dataframe is None:
            self.dataframe = pd.DataFrame([data_dict])
        else:
            # Append the data_dict to the existing dataframe
            new_row = pd.DataFrame([data_dict])
            self.dataframe = pd.concat([self.dataframe, new_row], ignore_index=True)

        # Write the updated dataframe to the CSV file
        self.dataframe.to_csv(self.filename, index=False)
        


def run_multiple_kokkos_apps(process_strings, batch_sizes, num_concurrent, run_limit, enable_cuda=False, openmp=False, output_file = 'output.csv'):

    if enable_cuda:
        device = DeviceManager(num_concurrent)
    # populate process objects:
    pepper_procs = []
    proc_id = 0
    for process_string in process_strings:
        for batch_size in batch_sizes:
            tmp_proc = PepperProcess(proc_id,process=process_string,batch_size=batch_size)
            if openmp:
                tmp_proc.openmp = True
            pepper_procs.append(tmp_proc)
            proc_id +=1
    
    running_processes = []
    completed_processes = []

    datalog = DataLogger(output_file)
    
    for pepper_proc in pepper_procs:
        # Launch new processes until reaching the maximum concurrency
        while len(running_processes) >= num_concurrent:
            for process in running_processes:
                is_done, results = process.check(run_limit)
                if is_done:
                    done_process_string = process.config['process']
                    logger.info("%25s exited with %5d and ran for %5f seconds",done_process_string,results[2],process.duration)
                    completed_processes.append(results)
                    running_processes.remove(process)
                    logger.info("completed %5d out of %5d processes.",len(completed_processes),len(pepper_procs))

                    if enable_cuda:
                        device.pop(process)
                    
                    datalog.append(process.parsed_output)
                    break
                else:
                    logger.debug("%s still running",process.proc_id)
            else:
                time.sleep(1)  # Wait for a second before checking again

        # Launch the application subprocess
        cuda_index = -1
        if enable_cuda:
            device.append(pepper_proc)
        pepper_proc.launch()
        running_processes.append(pepper_proc)
    
   # Wait for the remaining processes to complete
    while len(running_processes) > 0:
        for process in running_processes:
            is_done, results = process.check(run_limit)
            if is_done:
                done_process_string = process.config['process']
                logger.info("%15s exited with %5d and ran for %5f seconds",done_process_string,results[2],process.duration)
                logger.info("completed %5d out of %5d processes.",len(completed_processes),len(pepper_procs))
                completed_processes.append(results)
                running_processes.remove(process)

                if enable_cuda:
                    device.pop(process)
                break
            else:
                logger.debug("%s still running",process.proc_id)
        else:
            time.sleep(1)  # Wait for a second before checking again
    

processes = [
   "g g -> t tb",
   "g g -> t tb g",
   "g g -> t tb g g",
   "g g -> t tb g g g",
   "g g -> t tb g g g g",

   "d u  -> d u",
   "g g  -> d d*",

   "d u  -> d u g",
   "g g  -> g g g",
   "d u* -> d u* g",

   "g g  -> g g g g",
   "d db -> u s ub sb",

   "d db -> g u s ub sb",
   "d d  -> g d d u ub",

   "d db -> u ub s sb c cb",

   "d db -> e- e+ g",
   "d db -> e- e+ d db",
   "d db -> e- e+ g d db",
   "d db -> e- e+ d d db db",
]

def main():
   ''' simple starter program that can be copied for use when starting a new script. '''
   logging_format = '%(asctime)s %(levelname)s:%(name)s:%(message)s'
   logging_datefmt = '%Y-%m-%d %H:%M:%S'
   logging_level = logging.INFO
   
   parser = argparse.ArgumentParser(description='')
   parser.add_argument('-c','--concur',help='number of concurrent processes',type=int,required=True)
   parser.add_argument('-r','--run-limit',help='limit each app to only run for this number of sections',type=int,default=600)

   parser.add_argument('-o','--output',help='output csv file',default='pepper_runs.csv')

   parser.add_argument('--cuda', default=False, action='store_true', help="enable cuda")
   parser.add_argument('--openmp', default=False, action='store_true', help="enable openmp")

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

   # for V100
   if args.cuda:
      batch_sizes = [ 2 ** i for i in range(7,19)]
   elif args.openmp:
      # for 2x Skylake 8180
      batch_sizes = [8,16,32,48,56,64,128]

   run_multiple_kokkos_apps(processes,batch_sizes,args.concur, args.run_limit, 
                            args.cuda,args.openmp,args.output)



if __name__ == "__main__":
   main()