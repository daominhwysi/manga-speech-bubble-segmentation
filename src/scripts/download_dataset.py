
from roboflow import Roboflow
rf = Roboflow(api_key="P3FPqjdT3M8cUVClBV2n")
project = rf.workspace("dao-minh-uyi1j").project("my-first-project-mynii")
version = project.version(9)
dataset = version.download("png-mask-semantic")
                