import os


def gen_img_mask_file():
    img_dir = 'projects/humanseg/data/0230/imgs'
    img_mask_file = 'projects/humanseg/data/0230/img_mask_file.txt'
    f = open(img_mask_file, 'w')
    for img_name in os.listdir(img_dir):
        mask_name = img_name.replace('jpg', 'png')
        txt = f'imgs/{img_name} label/{mask_name}\n'
        f.write(txt)
    f.close()


if __name__ == "__main__":
    gen_img_mask_file()