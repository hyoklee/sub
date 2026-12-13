import cte_read as cr
import numpy as np
import pandas as pd
import json
from datetime import datetime

def fmt_shape(tag):
    dtype, shape = cr.shape(tag)
    return f"{dtype} {shape}"

output = {}

h5 = cr.h5_tag()
output['shape_X'] = fmt_shape(cr.h5_tag('X'))
output['shape_y'] = fmt_shape(cr.h5_tag('y'))
output['shape_datetimes'] = fmt_shape(cr.h5_tag('datetimes'))
output['shape_ship_type'] = fmt_shape(cr.h5_tag('ship_info/type'))

print('Reading X..')
X = cr.read_array(cr.h5_tag('X'))
output['n_windows'] = X.shape[0]
output['n_channels'] = X.shape[1]
output['n_freq_bands'] = X.shape[2]

print('Reading datetimes')
dts = cr.read_array(cr.h5_tag('datetimes'))
start = dts[0]
end = dts[-1]
period_days = (end - start) / np.timedelta64(1,'D')
output['period_days'] = float(period_days)
output['start_datetime'] = str(start)
output['end_datetime'] = str(end)
output['sample_interval_seconds'] = float((dts[1]-dts[0]) / np.timedelta64(1,'s'))

print('Channel variances')
chan_vars = X.var(axis=(0,2))
noisy_channels = np.where(chan_vars > np.percentile(chan_vars,95))[0]
output['top_var_channel'] = int(noisy_channels[0]) if noisy_channels.size>0 else None
output['avg_variance'] = float(chan_vars.mean())

print('Reading fbands.csv')
fbands_bytes = cr.read_file('fbands.csv')
fbands_io = pd.read_csv(pd.compat.StringIO(fbands_bytes.decode()))
output['fbands_n_rows'] = len(fbands_io)
output['fbands_columns'] = list(fbands_io.columns)

print('Reading y')
y = cr.read_array(cr.h5_tag('y'))
ship_type = cr.read_array(cr.h5_tag('ship_info/type'))
output['y_shape'] = y.shape
if y.ndim==1 and y.dtype.kind in 'uf':
    far = y > 1000
    near = ~far
    output['class_balance'] = {
        'near': int(near.sum()),
        'far': int(far.sum()),
        'near_percent': float(near.mean()*100),
        'far_percent': float(far.mean()*100)
    }
else:
    values, counts = np.unique(y, return_counts=True)
    output['class_distribution'] = dict(zip(values.astype(str), counts))

print('All done')
with open('verify_results.json','w') as f:
    json.dump(output,f,indent=2)
