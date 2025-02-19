FROM gitlab-registry.cern.ch/linuxsupport/alma9-base:20250108-1.x86_64
ENTRYPOINT ["/usr/local/bin/pepper"]
CMD []
WORKDIR /spice-mc

ENV MPI_HOME=/usr/lib64/openmpi

# Get build and runtime dependencies
RUN dnf makecache --refresh \
	    && dnf install -y epel-release \
	    && dnf install -y gcc g++ git cmake openmpi-devel python3-lhapdf \
	    && dnf install -y lhapdf-devel hdf5-openmpi python3-h5py-openmpi \
	    && lhapdf install NNPDF30_nlo_as_0118

# Get Pepper (git-clone is only needed if the Dockerfile is distributed as
# a standalone file, we instead add all files from the repository here)
#RUN git clone --branch native --depth 1 \
#	    https://gitlab.com/spice-mc/pepper.git pepper-native \
#	    && cd pepper-native
ADD . ./

RUN cmake -S . -B build \
	    	-DCMAKE_BUILD_TYPE=Release \
	    	-DCMAKE_INSTALL_PREFIX="/usr/local" \
	    	-DPEPPER_VCL_DISABLED=1 \
	    && cmake --build build -j 4 --target install \
	    && rm -rf build

# Remove build-only dependencies and clean up
RUN dnf remove -y g++ git cmake && dnf clean all
