clear;clc;
res_path = getenv('DRNTTLRNET_RESULT_FILE');
if isempty(res_path)
    res_path = 'Test_result.mat';
end
load(res_path);
% load(res_path)
psnr_total=0.0;
ssim_total=0.0;
sam_total=0.0;
rmse_total=0.0;
ergas_total=0.0;
psnr_list = zeros(8,1);
ssim_list = zeros(8,1);
sam_list = zeros(8,1);
rmse_list= zeros(8,1);
ergas_list =zeros(8,1);
for i=1:8
    Z = squeeze(pred(i,:,:,:));
    %Z = double(Z);
    S = squeeze(truth(i,:,:,:));
    %S = double(S);
    
    Z(Z>1.0) = 1.0;
    Z(Z<0.0) = 0.0;
    
    [psnr, rmse, ergas, sam, uiqi, ssim] = quality_assessment(double(im2uint8(S)), double(im2uint8(Z)), 0, 1);
    %[psnr,ssim,sam,ergas,rmse] = quality_asses(double(im2uint8(S)), double(im2uint8(Z)));
    pred1(1,i) = psnr;
    pred1(2,i) = rmse;
    pred1(3,i) = ergas;
    pred1(4,i) = sam;
    %pred(5,i) = uiqi;
    pred1(6,i) = ssim;
    psnr_list(i,1) = psnr;
    ssim_list(i,1) = ssim;
    sam_list(i,1) = sam;
    rmse_list(i,1) = rmse;
    ergas_list(i,1) = ergas;

    psnr_total = psnr_total+psnr;
    ssim_total = ssim_total+ssim;
    sam_total = sam_total+sam;
    rmse_total = rmse_total+rmse;
    ergas_total =ergas_total + ergas;
end
psnr = mean(psnr_list);
psnr_std = std(psnr_list);
ssim = mean(ssim_list);
ssim_std = std(ssim_list);
sam = mean(sam_list);
sam_std = std(sam_list);
rmse = mean(rmse_list);
ergas = mean(ergas_list);
ergas_std = std(ergas_list);

fprintf('The PNSR=%f +- %f\n',psnr,psnr_std);
fprintf('The SSIM=%f +- %f\n',ssim,ssim_std);
fprintf('The SAM=%f +- %f\n',sam,sam_std);
fprintf('The RMSE=%f\n',rmse);
fprintf('The ERGAS=%f +- %f\n',ergas,ergas_std);
