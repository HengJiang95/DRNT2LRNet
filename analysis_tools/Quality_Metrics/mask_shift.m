mask_3d_shitf=zeros(256,310,28);
for i=1:28
    mask_3d_shitf(:,1+2*(i-1):2*(i-1)+256,i)=mask;

end
% for i =1:26
% mask(:,:,i)=MASK(0+i*1:350+(i-1)*1,1:260,i)
% end
