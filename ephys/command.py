import os
import click

from ephys.ophys import Ophys

@click.group()
def main():
    pass

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
@click.option('--supercat', is_flag=True)
def catgt(path, supercat):
    from .catgt import run_catgt
    run_catgt(path, supercat)

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
@click.option('--save_file', is_flag=True, default=True)
def probe(path, save_file):
    from .utils import finder
    from .spikeglx import plot_chanmap
    fn = finder(path, r'ap.meta$')
    plot_chanmap(fn, save_file=save_file)

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
@click.option('--metric', is_flag=True)
@click.option('--ks2', is_flag=True)
def runks(path, metric, ks2):
    if ks2:
        from .ks import run_ks2, Kilosort
        fns = run_ks2(path)
        if metric:
            print('Not implemented for Kilosort2. Run `ephys metric` to calculate metrics.')
    else:
        from .ks import run_ks4, Kilosort
        fns = run_ks4(path)

        if metric:
            for fn in fns:
                ks_dir = os.path.join(os.path.dirname(fn), 'kilosort4')
                ks_fn = os.path.join(ks_dir, 'params.py')
                if os.path.exists(ks_fn):
                    ks = Kilosort(ks_dir)
                    ks.save_metrics()

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
def metric(path):
    from .utils import finder
    from .ks import Kilosort
    fn = finder(path, 'params.py$')
    if fn is None:
        raise ValueError('No params.py found in the directory')
    fd = os.path.dirname(fn)
    ks = Kilosort(fd)
    ks.save_metrics()

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
@click.option('--metric', is_flag=True)
@click.option('--bmi', is_flag=True)
@click.option('--all', is_flag=True)
@click.option('--mua', is_flag=True)
@click.option('--obx', is_flag=True)
@click.option('--session', is_flag=True)
@click.option('--sync_chan', type=int, default=None, help='Digital input channel of the NI or OneBox stream that carries the sync pulses (default: 0)')
def saveks(path, metric, bmi, all, mua, obx, session, sync_chan):
    from .utils import finder
    from .ks import Kilosort
    
    fn = finder(path, 'params.py$')
    if not fn:
        raise ValueError('No params.py found in the directory')
    
    fd = os.path.dirname(fn)
    group = 'all' if all else 'mua' if mua else 'good'
    
    ks = Kilosort(fd, group=group)
    ks.load_waveforms()
    
    if not bmi:
        ks.load_sync()
        if obx:
            ks.load_obx(sync_chan=sync_chan)
        else:
            ks.load_nidq(sync_chan=sync_chan)
    
    if metric:
        ks.save_metrics()
    
    ks.save(session=session)

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
@click.option('--nidq', is_flag=True)
@click.option('--tdms', is_flag=True)
def bmi(path, nidq, tdms):
    from .bmi import BMI
    bmi = BMI(path)
    bmi.save_mua()
    if nidq:
        bmi.save_nidq()
    elif tdms:
        bmi.save_tdms()

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
@click.option('--type', type=click.Choice(['unity', 'pi']), default='unity')
def task(path, type):
    from .task import Task
    task = Task(path=path, task_type=type)
    task.save()
    task.summary()
    task.plot()

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
@click.option('--task', type=click.Choice(['vr', 'none']), default='none')
def vrec(path, task):
    from .ophys import VRec
    vrec = VRec(path, task=task)
    print(vrec)
    vrec.save()

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
def ophys(path):
    ophys = Ophys(path)
    print(ophys)

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
@click.option('--fs', type=float, default=None, help='Frame rate (Hz), when the one suite2p ran with was wrong')
@click.option('--neucoeff', type=float, default=0.7)
def s2p(path, fs, neucoeff):
    from .ophys import Suite2p
    suite2p = Suite2p(path, fs=fs, neucoeff=neucoeff)
    print(suite2p)
    suite2p.save()

@main.command('zip')
@click.option('--path', type=click.Path(exists=True), default=None)
@click.option('--keep', is_flag=True, help='Keep each .bin, which is otherwise removed once its .cbin is verified')
def zip_(path, keep):
    """Compress SpikeGLX .bin files into .cbin/.ch with mtscomp."""
    from .archive import zip_bin
    zip_bin(path, keep=keep)

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
@click.option('--keep', is_flag=True, help='Keep each .cbin/.ch, which is otherwise removed once its .bin is verified')
def unzip(path, keep):
    """Restore .bin files from mtscomp .cbin/.ch."""
    from .archive import unzip_bin
    unzip_bin(path, keep=keep)

@main.command()
@click.option('--path', type=click.Path(exists=True), default=None)
def clean(path):
    """Remove the phy cache (.phy) and Kilosort's temp_wh.dat."""
    from .archive import clean_cache
    clean_cache(path)